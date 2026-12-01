"""Atlas lane D2 design probes P2 (operators), P3 (sound skipping), P4 (coverage), P6 (scale).

Design instrument, not a baseline or a claim. One file, subcommands:
  prep    build evidence units + labelled dev tasks per corpus (CPU)
  encode  encode units / unit half-views / queries / oracle needs (GPU, via gpu_queue)
  p2 p3 p4 p6   CPU analyses; results go to results/*.json next to this file

Data and encodings live under C:/Users/devan/lsr_atlas_data/ (ops/ and enc/).
Never opens confirm / holdout / sealed paths (loaders enforce this).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A = HERE.parents[1]
sys.path.insert(0, str(A / "bench"))
DATA = Path("C:/Users/devan/lsr_atlas_data")
OPS = DATA / "ops"
ENC = Path(os.environ.get("OPS_ENC", DATA / "enc"))
RES = Path(os.environ.get("OPS_RES", HERE / "results"))
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
MUSIQUE = DATA / "hf/datasets--dgslibisey--MuSiQue/snapshots/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl"
DOLPHIN = Path("C:/Users/devan/Projects/benchmarks/dolphinbench")
ICICI = Path("C:/corpus-data/icici-demo")
CHUNK = 1500          # max characters per evidence unit
MUSIQUE_N = 500       # first N questions of the public MuSiQue dev file
CORPORA = ["dolphin-alex", "dolphin-morgan", "dolphin-riley", "musique-dev500", "icici"]
ENCODERS = {"bge-small": ("BAAI/bge-small-en-v1.5",
                          "Represent this sentence for searching relevant passages: ", ""),
            "nomic": ("nomic-ai/nomic-embed-text-v1.5", "search_query: ", "search_document: ")}
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its
this that these those there their they them he she his her we our you your i me my do does did done have has had
not no yes can could would should will shall may might must what which who whom whose when where why how than then
so such into over under about after before between during also any all each every some more most other only own same
very just up out off again further once here both few nor too s t don now get got per via within without upon""".split())


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def jdump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf8")


def words(text):
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) > 2 and w not in STOP:
            out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


KEY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?|[A-Za-z]*\d[\w./-]*\d\w*|\d{2,})\b")


def keys(text):
    out = set()
    for m in KEY_RE.findall(text):
        k = m.replace(",", "").lower()
        if k in STOP or len(k) < 2:
            continue
        out.add(k)
    return out


def chunks(text, size=CHUNK):
    text = text.strip()
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            if cut < 0:
                cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut > 0 else end
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        start = end
    return out


def halves(text):
    mid = len(text) // 2
    cut = text.find(" ", mid)
    cut = mid if cut < 0 else cut
    a, b = text[:cut].strip(), text[cut:].strip()
    return a or text, b or text


def split_of(task_id):
    return "fit" if int(sha(task_id.encode())[:8], 16) % 2 == 0 else "test"


# ---------------------------------------------------------------- prep
def build_units(docs, order=None):
    """docs: list of (doc_id, text, meta). Returns units list and doc->unit ids."""
    units, doc_units = [], {}
    for doc_id, text, meta in docs:
        ids = []
        for j, piece in enumerate(chunks(text)):
            ids.append(len(units))
            units.append(dict(u=len(units), doc=doc_id, part=j, text=piece, **meta))
        doc_units[doc_id] = ids
    return units, doc_units


def prep_dolphin():
    import yaml
    from loaders import dolphin
    for corpus in dolphin(DOLPHIN):
        persona = corpus.id.split("/")[1]
        facts = {str(f["id"]): f for f in yaml.load(
            (DOLPHIN / "registry/personas" / persona / "facts.yaml").read_text(encoding="utf8"),
            Loader=getattr(yaml, "CBaseLoader", yaml.BaseLoader))["facts"]}
        docs = sorted(corpus.documents.values(), key=lambda d: (d.title, d.id))
        units, doc_units = build_units([(d.id, d.text, dict(date=d.title)) for d in docs])
        tasks = []
        for t in corpus.tasks:
            groups, seen = [], set()
            for g in t.evidence:
                fid = g.label.split()[-1]
                for sid in g.ids:           # loader mode "all": every source session is needed
                    if sid in seen:
                        continue
                    seen.add(sid)
                    groups.append(dict(label=f"session {sid}", units=doc_units[sid],
                                       need=facts[fid]["statement"]))
            tasks.append(dict(id=t.id, q=t.question, groups=groups, split=split_of(t.id)))
        # continuity edges: consecutive sessions in narrative order
        succ = [(doc_units[a.id][-1], doc_units[b.id][0]) for a, b in zip(docs, docs[1:])]
        save_corpus(f"dolphin-{persona}", units, tasks, succ, "consecutive sessions (narrative date order)")


def prep_musique():
    allrows = [json.loads(l) for l in MUSIQUE.read_text(encoding="utf8").splitlines()]
    rows = []
    for prefix, k in (("2hop", 200), ("3hop", 150), ("4hop", 150)):   # first k of each hop type, file order
        rows += [r for r in allrows if r["id"].startswith(prefix)][:k]
    docs, index = [], {}
    for r in rows:
        for p in r["paragraphs"]:
            key = p["title"] + "\n" + p["paragraph_text"]
            if key not in index:
                index[key] = sha(key.encode())[:16]
                docs.append((index[key], key, dict(title=p["title"])))
    units, doc_units = build_units(docs)
    tasks = []
    for r in rows:
        paras = {p["idx"]: p for p in r["paragraphs"]}
        answers, groups = {}, []
        for h, step in enumerate(r["question_decomposition"]):
            sub = step["question"]
            for k, v in answers.items():
                sub = sub.replace(f"#{k}", v)
            answers[h + 1] = step["answer"]
            p = paras[step["paragraph_support_idx"]]
            did = index[p["title"] + "\n" + p["paragraph_text"]]
            groups.append(dict(label=f"hop {h+1}", hop=h + 1, units=doc_units[did],
                               need=sub.replace(">>", " ")))
        tasks.append(dict(id=r["id"], q=r["question"], groups=groups, split=split_of(r["id"])))
    by_title = defaultdict(list)
    for u in units:
        by_title[u["title"]].append(u["u"])
    succ = [(a, b) for ids in by_title.values() for a, b in zip(ids, ids[1:])]
    save_corpus("musique-dev500", units, tasks, succ, "paragraphs sharing a Wikipedia title")


ICICI_TASKS = [  # (id, question, [group patterns]); pattern = doc_id regex or ("title", regex)
    ("q01", "What documents do I need to process a customer name change?", [r"^int-sop-sr-nam-"]),
    ("q02", "How long do we have to complete an address change?", [r"^int-sop-sr-adr-"]),
    ("q03", "Which forms are used to register, change or cancel a nomination?", [r"^int-sop-sr-nom-"]),
    ("q04", "What is the turnaround for a dormant account reactivation?", [r"^int-sop-sr-dor-"]),
    ("q05", "Can we charge a customer to reactivate an inoperative account?", [r"^int-sop-sr-dor-"]),
    ("q06", "What do I need for a name change on a private limited company account?", [r"^int-sop-sr-nam-ent-pvt$"]),
    ("q07", "What do I need for a name change on a sole proprietorship account?", [r"^int-sop-sr-nam-ent-spr$"]),
    ("q08", "A minor's account - the minor just turned 18. What changes?", [r"^int-sop-sr-[a-z]+-ind-min$"]),
    ("q09", "An NRI customer wants to change their address. Anything different?", [r"^int-sop-sr-adr-ind-nri$"]),
    ("q10", "Customer holds a Small Account. What limits apply?", [r"^int-add-sr-[a-z]+-small$"]),
    ("q11", "What's our re-KYC procedure, and what RBI rule requires it?",
     [r"^int-sop-sr-kyc-", ("title", r"Master Direction - Know Your Customer")]),
    ("q12", "Why do we need two activity proofs for a proprietorship?",
     [r"^int-sop-sr-[a-z]+-ent-spr$", ("title", r"Master Direction - Know Your Customer")]),
    ("q13", "A customer disputes an unauthorised UPI debit. What's our liability?",
     [r"^int-grv-", ("title", r"Limiting Liability of Customers")]),
    ("q15", "Where does the 10-year unclaimed deposit rule come from?",
     [("title", r"Depositor Education and Awareness Fund")]),
    ("q18", "Customer wants to deposit Rs 60,000 cash and has no PAN.", [("title", r"114B")]),
    ("q21", "Can I split a Rs 30,00,000 approval into two to keep it at branch level?", [r"^int-auth-"]),
    ("q23", "Is the 24x7 RTGS availability circular still in force?", [r"^rbi-notif-11998$"]),
    ("q24", "Quote me the current rule on Certificate of Authorisation perpetual validity.", [r"^rbi-notif-12000$"]),
    ("q26", "Give me the latest Master Direction on KYC.", [r"^rbi-notif-11566$"]),
    ("q27", "Compare what a Metro branch and a Rural branch can approve without escalation.",
     [r"^int-auth-metro$", r"^int-auth-rural$"]),
    ("q30", "What's the full escalation path if a customer is unhappy, up to the Ombudsman?",
     [r"^int-grv-", ("title", r"Ombudsman")]),
]


def prep_icici():
    manifest = [json.loads(l) for l in (ICICI / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    docs = []
    for d in manifest:
        if not d.get("text_path"):
            continue
        p = ICICI / d["text_path"]
        text = p.read_text(encoding="utf8", errors="replace")
        if text.strip():
            docs.append((d["doc_id"], (d["title"] + "\n" + text) if d["title"] else text,
                         dict(status=d["status"], date=d.get("doc_date", ""))))
    units, doc_units = build_units(docs)
    meta = {d["doc_id"]: d for d in manifest}
    tasks = []
    for tid, q, pats in ICICI_TASKS:
        groups = []
        for pat in pats:
            if isinstance(pat, tuple):
                ids = [i for i in doc_units if re.search(pat[1], meta[i]["title"], re.I)]
            else:
                ids = [i for i in doc_units if re.search(pat, i)]
            if not ids:
                raise ValueError(f"icici {tid}: no documents for {pat}")
            groups.append(dict(label=str(pat), units=[u for i in ids for u in doc_units[i]], docs=ids))
        tasks.append(dict(id=tid, q=q, groups=groups, split=split_of("icici/" + tid)))
    succ = [(a, b) for ids in doc_units.values() for a, b in zip(ids, ids[1:])]
    sup = []
    for d in manifest:  # corpus metadata supersession (ingest-time metadata, not labels)
        for s in d.get("supersedes") or []:
            if s in doc_units and d["doc_id"] in doc_units:
                sup.append((doc_units[d["doc_id"]][0], doc_units[s][0]))
    for l in (ICICI / "supersession.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(l)   # corpus-side derived status file (text-derived links), not task labels
        for s in set(r.get("superseded_by") or []):
            if s in doc_units and r["doc_id"] in doc_units:
                sup.append((doc_units[s][0], doc_units[r["doc_id"]][0]))
    save_corpus("icici", units, tasks, succ + sup,
                f"adjacent chunks of the same document + {len(sup)} manifest supersedes links")


def save_corpus(name, units, tasks, succ, succ_note):
    out = OPS / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "units.jsonl").open("w", encoding="utf8") as f:
        for u in units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    jdump(out / "tasks.json", tasks)
    np.save(out / "succ.npy", np.array(succ, dtype=np.int64).reshape(-1, 2))
    h = sha("".join(u["doc"] + "\x00" + u["text"] + "\x01" for u in units).encode())
    info = dict(corpus=name, units=len(units), docs=len({u["doc"] for u in units}), tasks=len(tasks),
                fit=sum(t["split"] == "fit" for t in tasks), test=sum(t["split"] == "test" for t in tasks),
                groups=sum(len(t["groups"]) for t in tasks), succ_edges=len(succ), succ_note=succ_note,
                units_sha256=h, chars=sum(len(u["text"]) for u in units), chunk=CHUNK)
    jdump(out / "info.json", info)
    print(json.dumps(info))


V3_ENC = {"bge-small": ("bge", "cls"), "nomic": ("nomic", "mean")}   # existing shared-cache vectors, not re-encoded
V3_HUB = {"bge-small": "BAAI/bge-small-en-v1.5", "nomic": "nomic-ai/nomic-embed-text-v1.5"}


def panel_dir(name):
    """'v3-musique_eval80' -> d2-v3/, 'v4-...' -> d2-v4/ (shared D2 panels of P1/P7/P8/reader)."""
    return DATA / "probes/space" / f"d2-{name.split('-', 1)[0]}"


def is_panel(name):
    return re.match(r"v\d+-", name) is not None


def v3_identity(obj):
    return sha(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode())


def grouped_split(tasks, unit_doc):
    """Amendment 8 (codex blocker 4): tasks that share any gold source document fall in ONE connected component
    and the whole component goes to the same side (sha256 parity of the component's smallest task id)."""
    parent = list(range(len(tasks)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for i, t in enumerate(tasks):
        for g in t["groups"]:
            for u in g["units"]:
                d = unit_doc[u]
                if d in owner:
                    parent[root(i)] = root(owner[d])
                else:
                    owner[d] = i
    comp = defaultdict(list)
    for i in range(len(tasks)):
        comp[root(i)].append(i)
    for members in comp.values():
        s = split_of(min(tasks[i]["id"] for i in members))
        for i in members:
            tasks[i]["split"] = s
    return len(comp)


def split_leakage(tasks, unit_doc):
    side = defaultdict(set)
    for t in tasks:
        for g in t["groups"]:
            for u in g["units"]:
                side[unit_doc[u]].add(t["split"])
    return sum(len(s) > 1 for s in side.values())


def load_v3(name):
    """D2 panel -> ops corpus form. Localized labels only; groups without a located unit are dropped
    (same as P1/P8 localized recall). Split: panel notes.fit when present (MuSiQue), else the source-grouped split
    (amendment 8; was sha256 task-id parity). succ = within-document adjacency of consecutive units."""
    panel = json.loads((panel_dir(name) / f"{name.split('-', 1)[1]}.json").read_text(encoding="utf-8-sig"))
    units = [dict(u=i, doc=x["document_id"], text=x["text"], start=int(x["start"]), uid=x["id"])
             for i, x in enumerate(panel["units"])]
    ids = {x["id"]: i for i, x in enumerate(panel["units"])}
    fitset = set(panel.get("notes", {}).get("fit", []))
    tasks, dropped = [], 0
    for t in panel["tasks"]:
        groups = [dict(label=g["label"], kind=g.get("kind"), units=[ids[x] for x in g["units"]])
                  for g in t["groups"] if g["units"]]
        dropped += len(t["groups"]) - len(groups)
        if groups:
            split = ("fit" if t["id"] in fitset else "test") if fitset else "test"
            tasks.append(dict(id=t["id"], q=t["question"], groups=groups, split=split))
    unit_doc = [u["doc"] for u in units]
    split_rule = "panel notes.fit" if fitset else f"source-grouped ({grouped_split(tasks, unit_doc)} components)"
    by_doc = defaultdict(list)
    for u in units:
        by_doc[u["doc"]].append(u)
    succ = [(a["u"], b["u"]) for us in by_doc.values()
            for a, b in zip(sorted(us, key=lambda x: x["start"]), sorted(us, key=lambda x: x["start"])[1:])]
    info = dict(corpus=name, units=len(units), docs=len(by_doc), tasks=len(tasks),
                fit=sum(t["split"] == "fit" for t in tasks), test=sum(t["split"] == "test" for t in tasks),
                groups=sum(len(t["groups"]) for t in tasks), unlocated_groups_dropped=dropped,
                split_rule=split_rule, gold_docs_on_both_sides=split_leakage(tasks, unit_doc),
                succ_edges=len(succ), succ_note="within-document adjacency",
                input_ids=[v3_identity([x["text"] for x in panel["units"]]),
                           v3_identity([x["question"] for x in panel["tasks"]])],
                task_rows=[i for i, t in enumerate(panel["tasks"]) if any(g["units"] for g in t["groups"])])
    return units, tasks, np.array(succ, dtype=np.int64).reshape(-1, 2), info


PERM_NOTE = {}


def permuted_cache(name, sub, info):
    """Find a cache bound to another panel version of the same panel whose units are the same (unit id -> text)
    set and whose questions are identical; return it with the row permutation into this panel's unit order."""
    base = name.split("-", 1)[1]
    cur = json.loads((panel_dir(name) / f"{base}.json").read_text(encoding="utf-8-sig"))
    for other in sorted((DATA / "probes/space").glob(f"d2-v*/{base}.json")):
        if other.parent == panel_dir(name):
            continue
        op = json.loads(other.read_text(encoding="utf-8-sig"))
        oid = [v3_identity([x["text"] for x in op["units"]]), v3_identity([x["question"] for x in op["tasks"]])]
        if oid[1] != info["input_ids"][1] or len(op["units"]) != len(cur["units"]):
            continue
        row = {x["id"]: (i, x["text"]) for i, x in enumerate(op["units"])}
        if any(x["id"] not in row or row[x["id"]][1] != x["text"] for x in cur["units"]):
            continue
        for p in (DATA / "enc" / base / sub).glob("*/meta.json"):
            m = json.loads(p.read_text(encoding="utf8"))
            if m.get("input_ids") == oid:
                PERM_NOTE[(name, sub)] = dict(panel=str(other), cache_input_ids=oid,
                                              check="every unit id present with identical text")
                return [(p.parent, m)], np.array([row[x["id"]][0] for x in cur["units"]])
    return [], None


def load_v3_enc(name, enc, info):
    """Shared-cache vectors bound to the prepared panel (amendment 8, codex blocker 4): the cache is chosen by
    ordered-content identity (unit texts + task questions), its array bytes must match the recorded digests,
    the model identity must be the named hub model, and the row counts must match the panel."""
    sub, pool = V3_ENC[enc]
    rows = []
    for p in (DATA / "enc" / name.split("-", 1)[1] / sub).glob("*/meta.json"):
        m = json.loads(p.read_text(encoding="utf8"))
        if m.get("input_ids") == info["input_ids"]:
            rows.append((p.parent, m))
    perm = None
    if not rows:     # same units in another order (D2-v4 ICICI shuffle): bind by unit id + identical text
        rows, perm = permuted_cache(name, sub, info)
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one shared cache bound to {name}/{sub} inputs, found {len(rows)}")
    cache, meta = rows[0]
    weights = meta.get("model_identity", {}).get("weights") or []
    if not weights or weights[0] != V3_HUB[enc]:
        raise ValueError(f"model identity mismatch for {cache}: {weights}")
    E, digests = {}, {}
    for k, leaf in (("units", f"doc-{pool}.npy"), ("queries", f"query-{pool}.npy")):
        digests[leaf] = sha((cache / leaf).read_bytes())
        if digests[leaf] != meta["vector_sha256"][leaf]:
            raise ValueError(f"vector bytes changed: {cache / leaf}")
        E[k] = np.load(cache / leaf, allow_pickle=False).astype(np.float32)
    if perm is not None:
        E["units"] = E["units"][perm]
    if len(E["units"]) != info["units"] or len(E["queries"]) <= max(info["task_rows"]):
        raise ValueError(f"row counts do not match the panel for {cache}")
    E["queries"] = E["queries"][info["task_rows"]]
    E["head"] = E["tail"] = None
    E["needs"] = np.zeros((0, E["units"].shape[1]), np.float32)
    binding = dict(cache=str(cache), input_ids=info["input_ids"], model=weights, pooling=pool,
                   array_sha256=digests, model_code=meta.get("model_identity", {}).get("code"),
                   token_limit=meta.get("model_identity", {}).get("token_limit"),
                   unit_rows_permuted_from=(None if perm is None else PERM_NOTE.get((name, sub))))
    return E, dict(meta, cache=str(cache), binding=binding)


def load_corpus(name):
    if is_panel(name):
        return load_v3(name)
    out = OPS / name
    units = [json.loads(l) for l in (out / "units.jsonl").read_text(encoding="utf8").split("\n") if l.strip()]
    tasks = json.loads((out / "tasks.json").read_text(encoding="utf8"))
    info = json.loads((out / "info.json").read_text(encoding="utf8"))
    unit_doc = [u["doc"] for u in units]
    info["split_rule"] = f"source-grouped ({grouped_split(tasks, unit_doc)} components; amendment 8)"
    info["gold_docs_on_both_sides"] = split_leakage(tasks, unit_doc)
    info["fit"] = sum(t["split"] == "fit" for t in tasks)
    info["test"] = sum(t["split"] == "test" for t in tasks)
    return units, tasks, np.load(out / "succ.npy"), info


# ---------------------------------------------------------------- encode (GPU)
def encode(corpora, encoders):
    import torch
    from sentence_transformers import SentenceTransformer
    sys.path.insert(0, str(SUTRA))
    from astra.tools.thermal_guard import thermal_pace
    torch.set_num_threads(4)
    for enc in encoders:
        hub, qp, dp = ENCODERS[enc]
        dev = os.environ.get("OPS_DEVICE", "cuda")
        model = SentenceTransformer(hub, device=dev, trust_remote_code=True)
        model.max_seq_length = 512
        if dev == "cuda":
            model.half()
        for name in corpora:
            units, tasks, _, info = load_corpus(name)
            out = ENC / name / enc
            meta_path = out / "meta.json"
            if meta_path.exists() and json.loads(meta_path.read_text())["units_sha256"] == info["units_sha256"]:
                print("cached", name, enc)
                continue
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            texts = [dp + u["text"] for u in units]
            parts = [halves(u["text"]) for u in units]

            def run(xs, bs=256):
                vecs = []
                order = np.argsort([len(x) for x in xs])[::-1]
                for i in range(0, len(xs), bs * 40):
                    sl = order[i:i + bs * 40]
                    vecs.append((sl, model.encode([xs[j] for j in sl], batch_size=bs,
                                                  normalize_embeddings=True, convert_to_numpy=True,
                                                  show_progress_bar=False).astype(np.float16)))
                    if dev == "cuda":
                        thermal_pace(target_c=82)
                full = np.zeros((len(xs), vecs[0][1].shape[1]), np.float16)
                for sl, v in vecs:
                    full[sl] = v
                return full

            Z = run(texts)
            t_units = time.time() - t0
            H = run([dp + a for a, _ in parts])
            T = run([dp + b for _, b in parts])
            Q = run([qp + t["q"] for t in tasks], 64)
            needs = [g.get("need", "") for t in tasks for g in t["groups"]]
            N = run([qp + n for n in needs], 64) if any(needs) else np.zeros((0, Z.shape[1]), np.float16)
            for k, v in dict(units=Z, head=H, tail=T, queries=Q, needs=N).items():
                np.save(out / f"{k}.npy", v)
            meta = dict(corpus=name, encoder=enc, hub=hub, units=len(units), dim=int(Z.shape[1]),
                        units_sha256=info["units_sha256"], unit_encode_s=round(t_units, 1),
                        units_per_s=round(len(units) / t_units, 1), total_s=round(time.time() - t0, 1),
                        dtype="float16", max_seq_length=512, query_prefix=qp, doc_prefix=dp,
                        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else 0,
                        files="units/head/tail/queries/needs .npy; head/tail = half-views by character midpoint",
                        producer="atlas_lane/probes/ops/ops_probe.py")
            jdump(meta_path, meta)
            print(json.dumps(meta), flush=True)
        del model
        torch.cuda.empty_cache()


ENC_KEYS = ("units", "head", "tail", "queries", "needs")


def ops_inputs(name, enc):
    """Ordered encoder inputs of an ops-native corpus, exactly as encode() builds them."""
    units, tasks, _, info = load_corpus(name)
    _, qp, dp = ENCODERS[enc]
    parts = [halves(u["text"]) for u in units]
    needs = [g.get("need", "") for t in tasks for g in t["groups"]]
    return dict(units=[dp + u["text"] for u in units], head=[dp + a for a, _ in parts],
                tail=[dp + b for _, b in parts], queries=[qp + t["q"] for t in tasks],
                needs=[qp + n for n in needs] if any(needs) else []), info


def bind(corpora, encoders, n_spot=32):
    """Amendment 8 (codex blocker 4): bind an ops-native cache to the prepared corpus. Records ordered-input
    digests, array digests, the model snapshot revision and encode settings, and re-encodes n_spot random rows of
    every array on CPU (fp32) to check that each cached row is the encoding of the corresponding input."""
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    for enc in encoders:
        hub = ENCODERS[enc][0]
        snap = Path(snapshot_download(hub, local_files_only=True))
        model = SentenceTransformer(str(snap), device="cpu", trust_remote_code=True)
        model.max_seq_length = 512
        for name in corpora:
            out = ENC / name / enc
            if is_panel(name) or not (out / "meta.json").exists():
                continue
            X, info = ops_inputs(name, enc)
            meta = json.loads((out / "meta.json").read_text())
            rng = np.random.default_rng(0)
            rec = dict(corpus=name, encoder=enc, hub=hub, revision=snap.name, units_sha256=info["units_sha256"],
                       cache_meta_units_sha256=meta["units_sha256"], max_seq_length=meta.get("max_seq_length"),
                       dtype=meta.get("dtype"), query_prefix=meta.get("query_prefix"), doc_prefix=meta.get("doc_prefix"),
                       input_sha256={}, array_sha256={}, spot={})
            ok = meta["units_sha256"] == info["units_sha256"]
            for k in ENC_KEYS:
                arr_path = out / f"{k}.npy"
                rec["input_sha256"][k] = v3_identity(X[k])
                rec["array_sha256"][k] = sha(arr_path.read_bytes())
                V = np.load(arr_path).astype(np.float32)
                if len(V) != len(X[k]):
                    ok = False
                    rec["spot"][k] = dict(error=f"rows {len(V)} != inputs {len(X[k])}")
                    continue
                if not len(V):
                    continue
                idx = rng.choice(len(V), min(n_spot, len(V)), replace=False)
                R = model.encode([X[k][j] for j in idx], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
                cos = (R * V[idx]).sum(1) / np.linalg.norm(V[idx], axis=1)
                # misalignment control: the same cached rows against a shifted input
                sh = (R * V[np.roll(idx, 1)]).sum(1) / np.linalg.norm(V[np.roll(idx, 1)], axis=1)
                rec["spot"][k] = dict(n=len(idx), min_cos=float(cos.min()), mean_cos=float(cos.mean()),
                                      shifted_mean_cos=float(sh.mean()))
                ok &= bool(cos.min() >= 0.99)
            rec["bound"] = bool(ok)
            jdump(RES / f"binding_{name}_{enc}.json", rec)
            print(json.dumps(rec), flush=True)


def load_enc(name, enc, info=None):
    if is_panel(name):
        return load_v3_enc(name, enc, info)
    out = ENC / name / enc
    rec_path = RES / f"binding_{name}_{enc}.json"
    if not rec_path.exists():
        raise RuntimeError(f"no binding receipt for {name}/{enc}; run `bind` first")
    rec = json.loads(rec_path.read_text(encoding="utf8"))
    X, cur = ops_inputs(name, enc)
    if not rec["bound"] or rec["units_sha256"] != cur["units_sha256"]:
        raise ValueError(f"cache {out} is not bound to the prepared corpus")
    E = {}
    for k in ENC_KEYS:
        b = (out / f"{k}.npy").read_bytes()
        if sha(b) != rec["array_sha256"][k] or v3_identity(X[k]) != rec["input_sha256"][k]:
            raise ValueError(f"{k}: array or ordered inputs changed since binding ({out})")
        E[k] = np.load(out / f"{k}.npy").astype(np.float32)
    meta = json.loads((out / "meta.json").read_text())
    return E, dict(meta, binding=rec)


# ---------------------------------------------------------------- metrics (corpus metric M)
def fit_metric(kind, Z, H, T, param=None):
    """Return a function x -> transformed, L2-normalized rows. Fitted on corpus units only (no labels)."""
    d = Z.shape[1]
    mu = Z.mean(0)
    if kind == "raw":
        return lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    C = np.cov((Z - mu).T)
    lam, U = np.linalg.eigh(C)
    lam, U = lam[::-1], U[:, ::-1]
    if kind == "center":
        W = np.eye(d)
    elif kind == "abtt":
        D = param or max(1, round(d / 100))
        W = np.eye(d) - U[:, :D] @ U[:, :D].T
    elif kind == "whiten":
        eps = (param or 0.1) * lam.mean()
        W = U @ np.diag(1 / np.sqrt(lam + eps)) @ U.T
    elif kind == "cca":   # label-free contrastive projection: shared directions between half-views
        Hc, Tc = H - mu, T - mu
        Cx = (Hc.T @ Tc + Tc.T @ Hc) / (2 * len(Z))
        eps = 0.01 * lam.mean()
        Sinv = U @ np.diag(1 / np.sqrt(lam + eps)) @ U.T
        mu_c, V = np.linalg.eigh(Sinv @ Cx @ Sinv)
        mu_c, V = mu_c[::-1], V[:, ::-1]
        r = param or d // 2
        W = Sinv @ V[:, :r] @ np.diag(np.sqrt(np.clip(mu_c[:r], 0, None)))
    else:
        raise ValueError(kind)

    def f(X):
        Y = (X - mu) @ W
        return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)
    return f


METRICS = [("raw", None), ("center", None), ("abtt", None), ("whiten", 0.01), ("whiten", 0.1),
           ("whiten", 1.0), ("whiten", 3.0), ("cca", None)]


# ---------------------------------------------------------------- relation operators T
def row_norm(A):
    import scipy.sparse as sp
    s = np.asarray(A.sum(1)).ravel()
    s[s == 0] = 1
    return sp.diags(1 / s) @ A


def topk_rows(A, k):
    import scipy.sparse as sp
    A = A.tocsr()
    rows, cols, vals = [], [], []
    for i in range(A.shape[0]):
        s, e = A.indptr[i], A.indptr[i + 1]
        if e == s:
            continue
        v, c = A.data[s:e], A.indices[s:e]
        if len(v) > k:
            sel = np.argpartition(-v, k)[:k]
            v, c = v[sel], c[sel]
        rows.extend([i] * len(c)); cols.extend(c); vals.extend(v)
    return sp.csr_matrix((vals, (rows, cols)), shape=A.shape)


def knn_graph(X, docs, k=10, block=1024):
    import scipy.sparse as sp
    n = len(X)
    rows, cols, vals = [], [], []
    for s in range(0, n, block):
        S = X[s:s + block] @ X.T
        S[docs[s:s + block, None] == docs[None, :]] = -9   # cross-document neighbours only
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        v = np.take_along_axis(S, idx, 1)
        rows.append(np.repeat(np.arange(s, s + S.shape[0]), k)); cols.append(idx.ravel()); vals.append(v.ravel())
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    keep = vals > 0
    A = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n, n))
    return A.maximum(A.T)


def key_graph(units, docs, k=10, max_doc_df=20, max_unit_df=60):
    import scipy.sparse as sp
    ukeys = [keys(u["text"]) for u in units]
    doc_df, unit_df = Counter(), Counter()
    seen = defaultdict(set)
    for u, ks in zip(units, ukeys):
        for key in ks:
            unit_df[key] += 1
            if u["doc"] not in seen[key]:
                seen[key].add(u["doc"]); doc_df[key] += 1
    vocab = {key: i for i, key in enumerate(k_ for k_ in doc_df if 2 <= doc_df[k_] <= max_doc_df
                                            and unit_df[k_] <= max_unit_df)}
    ndocs = len(set(docs.tolist()))
    rows, cols, vals = [], [], []
    for i, ks in enumerate(ukeys):
        for key in ks:
            j = vocab.get(key)
            if j is not None:
                rows.append(i); cols.append(j); vals.append(math.log(ndocs / doc_df[key]))
    X = sp.csr_matrix((vals, (rows, cols)), shape=(len(units), max(1, len(vocab))))
    Xs = X.copy(); Xs.data = np.sqrt(Xs.data)
    A = (Xs @ Xs.T).tocoo()
    keep = docs[A.row] != docs[A.col]
    A = sp.csr_matrix((A.data[keep], (A.row[keep], A.col[keep])), shape=A.shape)
    A = topk_rows(A, k)
    return A.maximum(A.T), X, vocab


SPANS = DATA / "ops" / "spans"
SPAN_ENC = {"bge-small": ("BAAI/bge-small-en-v1.5", ""), "nomic": ("nomic-ai/nomic-embed-text-v1.5", "search_document: ")}


def key_spans(units):
    """Candidate entity spans: the same KEY_RE proposals as the explicit key graph, with character offsets.
    One row per (unit, normalized key); offsets of every occurrence kept."""
    rows = []
    for i, u in enumerate(units):
        occ = defaultdict(list)
        for m in KEY_RE.finditer(u["text"]):
            k = m.group().replace(",", "").lower()
            if k in STOP or len(k) < 2:
                continue
            occ[k].append((m.start(), m.end()))
        rows += [(i, k, o) for k, o in occ.items()]
    return rows


def spans(corpora, encoders, bs=32):
    """Amendment 8: latent entity-span vectors (CPU, 4 threads, fp32 compute, fp16 store).
    iso = the normalized key string encoded alone (model pooling); ctx = mean of the encoder's last-layer token
    states over the span's tokens inside the unit's own encoding (one pass per unit, the unit's latent)."""
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    for enc in encoders:
        hub, dp = SPAN_ENC[enc]
        snap = Path(snapshot_download(hub, local_files_only=True))
        model = SentenceTransformer(str(snap), device="cpu", trust_remote_code=True)
        model.max_seq_length = 512
        tok = model.tokenizer
        for name in corpora:
            units, _, _, info = load_corpus(name)
            out = SPANS / name / enc
            ident = v3_identity([u["text"] for u in units])
            if (out / "meta.json").exists() and json.loads((out / "meta.json").read_text())["units_identity"] == ident:
                print("cached spans", name, enc)
                continue
            out.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            rows = key_spans(units)
            keylist = sorted({k for _, k, _ in rows})
            kid = {k: j for j, k in enumerate(keylist)}
            iso = model.encode([dp + k for k in keylist], batch_size=256, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
            t_iso = time.time() - t0
            by_unit = defaultdict(list)
            for r, (i, k, o) in enumerate(rows):
                by_unit[i].append((r, o))
            inner = model[0].auto_model
            nL = inner.config.num_hidden_layers
            layers = [l for l in CTX_LAYERS if l <= nL]
            ctx = np.zeros((len(layers), len(rows), iso.shape[1]), np.float32)
            umean = np.zeros((len(layers), len(units), iso.shape[1]), np.float32)
            have = np.zeros(len(rows), bool)
            todo = sorted(by_unit, key=lambda i: -len(units[i]["text"]))
            for s_ in range(0, len(todo), bs):
                batch = todo[s_:s_ + bs]
                texts = [dp + units[i]["text"] for i in batch]
                b = tok(texts, return_offsets_mapping=True, truncation=True, max_length=512, padding=True,
                        return_tensors="pt")
                offs_all = b.pop("offset_mapping").numpy()
                with torch.no_grad():
                    hs = inner(**b, output_hidden_states=True).hidden_states
                H = torch.stack([hs[l] for l in layers]).float().numpy()        # (L, B, T, d)
                am = b["attention_mask"].numpy().astype(bool)
                for bi, i in enumerate(batch):
                    offs = offs_all[bi]
                    real = am[bi] & (offs[:, 1] > offs[:, 0])
                    umean[:, i] = H[:, bi, real].mean(1)
                    for r, occ in by_unit[i]:
                        sel = np.zeros(len(offs), bool)
                        for x, y in occ:
                            sel |= real & (offs[:, 0] < y + len(dp)) & (offs[:, 1] > x + len(dp))
                        if sel.any():
                            ctx[:, r] = H[:, bi, sel].mean(1)
                            have[r] = True
            t_ctx = time.time() - t0 - t_iso
            np.savez(out / "spans.npz", unit=np.array([i for i, _, _ in rows], np.int32),
                     key=np.array([kid[k] for _, k, _ in rows], np.int32), iso=iso,
                     ctx=ctx.astype(np.float16), umean=umean.astype(np.float16), layers=np.array(layers), ctx_ok=have)
            (out / "keys.json").write_text(json.dumps(keylist, ensure_ascii=False), encoding="utf8")
            meta = dict(corpus=name, encoder=enc, hub=hub, revision=snap.name, units_identity=ident,
                        spans=len(rows), keys=len(keylist), ctx_truncated=int((~have).sum()),
                        iso_s=round(t_iso, 1), ctx_s=round(t_ctx, 1), threads=4, device="cpu",
                        npz_sha256=sha((out / "spans.npz").read_bytes()),
                        code_sha256=sha(Path(__file__).read_bytes()))
            jdump(out / "meta.json", meta)
            print(json.dumps(meta), flush=True)


def load_spans(name, enc, units):
    out = SPANS / name / enc
    meta = json.loads((out / "meta.json").read_text())
    if meta["units_identity"] != v3_identity([u["text"] for u in units]):
        raise ValueError(f"span cache {out} not bound to this corpus")
    if sha((out / "spans.npz").read_bytes()) != meta["npz_sha256"]:
        raise ValueError(f"span cache bytes changed {out}")
    z = np.load(out / "spans.npz")
    return {k: z[k] for k in z.files}, meta


CTX_LAYERS = (1, 3, 6, 12)


def span_vectors(spn, mode):
    """mode: 'iso' | 'ctx<L>' (layer-L contextual span state) | 'ctx<L>r' (minus the unit's mean token state at
    layer L, then ZCA-whitened over all spans of the corpus, label-free). Rows L2-normalized."""
    if mode == "iso":
        V = spn["iso"][spn["key"]].astype(np.float32)
        return V / np.linalg.norm(V, axis=1, keepdims=True), np.ones(len(V), bool)
    m = re.fullmatch(r"ctx(\d+)(r?)", mode)
    li = list(spn["layers"]).index(int(m.group(1)))
    V = spn["ctx"][li].astype(np.float32)
    ok = spn["ctx_ok"].astype(bool)
    if m.group(2):
        V = V - spn["umean"][li].astype(np.float32)[spn["unit"]]
        mu = V[ok].mean(0)
        lam, U = np.linalg.eigh(np.cov((V[ok] - mu).T))
        V = (V - mu) @ (U @ np.diag(1 / np.sqrt(np.clip(lam, 0, None) + 0.1 * lam.mean())) @ U.T)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    return V.astype(np.float32), ok


def latent_key_graph(spn, docs, mode, theta, k=10, max_doc_df=20, max_unit_df=60, nb=64, perm=None):
    """Latent analogue of key_graph: two units are linked when an entity span of one is within cosine theta of a
    span of the other (different documents); latent df of a span = distinct documents among its theta-neighbours
    (incl. itself), kept if 2..max_doc_df and units <= max_unit_df; weight sqrt(w_s w_t), w = log(ndocs/df).
    No string is stored or compared: the relation lives in the span vectors. At theta -> 1 with mode='iso' it
    reduces to the exact-string key graph (parity check). perm: unit relabelling (shuffled-binding control)."""
    import faiss
    import scipy.sparse as sp
    faiss.omp_set_num_threads(4)
    unit = spn["unit"].astype(np.int64)
    V, ok = span_vectors(spn, mode)
    unit, V = unit[ok], np.ascontiguousarray(V[ok])
    if perm is not None:
        unit = perm[unit]
    sdoc = docs[unit]
    n = len(docs)
    ndocs = len(set(docs.tolist()))
    index = faiss.IndexFlatIP(V.shape[1])
    index.add(V)
    D, I = index.search(V, nb)
    hit = (D >= theta) & (I >= 0)
    nd = np.where(hit, sdoc[np.where(I >= 0, I, 0)], -1)
    nu = np.where(hit, unit[np.where(I >= 0, I, 0)], -1)
    srt = np.sort(nd, 1)
    df = ((srt[:, 1:] != srt[:, :-1]) & (srt[:, 1:] >= 0)).sum(1) + (srt[:, 0] >= 0)
    srt = np.sort(nu, 1)
    udf = ((srt[:, 1:] != srt[:, :-1]) & (srt[:, 1:] >= 0)).sum(1) + (srt[:, 0] >= 0)
    keep = (df >= 2) & (df <= max_doc_df) & (udf <= max_unit_df) & (hit.sum(1) < nb)
    w = np.where(keep, np.log(ndocs / np.maximum(df, 1)), 0.0)
    rs, cs_ = np.nonzero(hit)
    t = I[rs, cs_]
    m = keep[rs] & keep[t] & (sdoc[rs] != sdoc[t])
    rs, t = rs[m], t[m]
    A = sp.csr_matrix((np.sqrt(w[rs] * w[t]), (unit[rs], unit[t])), shape=(n, n))
    A = topk_rows(A, k)
    return A.maximum(A.T), dict(spans=int(len(unit)), kept_spans=int(keep.sum()), pair_links=int(len(rs)))


def shuffled_key_graph(units, docs, perm, k=10):
    """Exact key graph with the unit -> key-set binding permuted (degree/key distribution kept)."""
    pu = [dict(units[int(j)], doc=units[i]["doc"]) for i, j in enumerate(np.argsort(perm))]
    return key_graph(pu, docs, k)[0]


def edge_overlap(A, B):
    """Fraction of A's (undirected) edges that are also edges of B."""
    a, b = A.tocoo(), B.tocsr()
    if a.nnz == 0:
        return None
    return float(np.mean(np.asarray(b[a.row, a.col]).ravel() > 0))


def succ_graph(succ, n):
    import scipy.sparse as sp
    if len(succ) == 0:
        return sp.csr_matrix((n, n))
    A = sp.csr_matrix((np.ones(len(succ)), (succ[:, 0], succ[:, 1])), shape=(n, n))
    return A.maximum(A.T)


# ---------------------------------------------------------------- evaluation helpers
def group_ranks(scores, groups):
    """scores: (n,) ; returns best (1-based) rank per group."""
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), np.int64)
    rank[order] = np.arange(1, len(scores) + 1)
    return [int(rank[g["units"]].min()) for g in groups]


def summarize(rank_lists, flags=None):
    allr = [r for rs in rank_lists for r in rs]
    out = {f"R@{k}": float(np.mean([r <= k for r in allr])) for k in (5, 20, 100)}
    full = [max(rs) for rs in rank_lists]
    out["task_all@20"] = float(np.mean([f <= 20 for f in full]))
    out["task_all@100"] = float(np.mean([f <= 100 for f in full]))
    out["k_for_100pct_median"] = float(np.median(full))
    out["k_for_100pct_p90"] = float(np.percentile(full, 90))
    out["groups"] = len(allr)
    if flags is not None:
        fl = [f for fs in flags for f in fs]
        for name in sorted(set(fl)):
            sel = [r for r, f in zip(allr, fl) if f == name]
            out[f"R@20[{name}]"] = float(np.mean([r <= 20 for r in sel]))
            out[f"R@100[{name}]"] = float(np.mean([r <= 100 for r in sel]))
            out[f"n[{name}]"] = len(sel)
    return out


def group_flags(name, tasks, units):
    """overlap class per group: zero content-word overlap with the question vs overlap; hop index."""
    flags = []
    for t in tasks:
        qw = words(t["q"])
        fs = []
        for g in t["groups"]:
            ov = any(qw & words(units[u]["text"]) for u in g["units"][:200])
            tag = "zero-overlap" if not ov else "overlap"
            if "hop" in g:
                tag += f"/hop{min(g['hop'], 3)}" + ("+" if g["hop"] >= 3 else "")
            fs.append(tag)
        flags.append(fs)
    return flags


class Ctx:
    """Everything one corpus x encoder needs for P2/P3/P4."""

    def __init__(self, name, enc):
        self.name, self.enc = name, enc
        self.units, self.tasks, self.succ, self.info = load_corpus(name)
        self.E, self.meta = load_enc(name, enc, self.info)
        self.docs = np.unique([u["doc"] for u in self.units], return_inverse=True)[1]
        self.flags = group_flags(name, self.tasks, self.units)
        self._graphs = {}

    def metric(self, kind, param):
        return fit_metric(kind, self.E["units"], self.E["head"], self.E["tail"], param)

    def graphs(self, ZM, mtag):
        """Graphs keyed by the metric tag (amendment 8: was id(ZM), unsafe under CPython id reuse).
        key/succ/latent graphs are metric-independent and built once."""
        if "_static" not in self._graphs:
            t0 = time.time()
            Ak, X, vocab = key_graph(self.units, self.docs)
            tk = time.time() - t0
            self._graphs["_static"] = dict(Ak=Ak, As=succ_graph(self.succ, len(self.units)), vocab=len(vocab), tk=tk)
        st = self._graphs["_static"]
        if mtag not in self._graphs:
            t0 = time.time()
            An = knn_graph(ZM, self.docs)
            tn = time.time() - t0
            Ak, As = st["Ak"], st["As"]
            self._graphs[mtag] = dict(key=row_norm(Ak), knn=row_norm(An), succ=row_norm(As),
                                      raw=dict(key=Ak, knn=An, succ=As),
                                      stats=dict(key_edges=int(Ak.nnz), knn_edges=int(An.nnz),
                                                 succ_edges=int(As.nnz), key_vocab=st["vocab"],
                                                 key_build_s=round(st["tk"], 2), knn_build_s=round(tn, 2)))
        return self._graphs[mtag]

    def latent_graphs(self):
        """Amendment 8: latent key relations (entity-span vectors) + shuffled-binding controls, if spans exist."""
        if "_latent" in self._graphs:
            return self._graphs["_latent"]
        G, stats = {}, {}
        if (SPANS / self.name / self.enc / "meta.json").exists():
            spn, smeta = load_spans(self.name, self.enc, self.units)
            stats["span_cache"] = {k: smeta[k] for k in ("spans", "keys", "ctx_truncated", "revision", "npz_sha256")}
            Ak = self._graphs["_static"]["Ak"]
            perm = np.random.default_rng(2000).permutation(len(self.units))
            t0 = time.time()
            G["key-shuf"] = shuffled_key_graph(self.units, self.docs, perm)
            stats["key-shuf"] = dict(edges=int(G["key-shuf"].nnz), build_s=round(time.time() - t0, 2),
                                     overlap_with_key=edge_overlap(G["key-shuf"], Ak))
            for mode, thetas in LATENT_THETAS.items():
                for th in thetas:
                    for shuf in (False, True):
                        if shuf and mode == "iso":
                            continue
                        tag = f"lkey-{mode}@{th}" + ("-shuf" if shuf else "")
                        t0 = time.time()
                        A, s = latent_key_graph(spn, self.docs, mode, th, perm=perm if shuf else None)
                        G[tag] = A
                        stats[tag] = dict(s, edges=int(A.nnz), build_s=round(time.time() - t0, 2),
                                          overlap_with_key=edge_overlap(A, Ak), key_recovered=edge_overlap(Ak, A))
                        print("latent graph", self.name, self.enc, tag, json.dumps(stats[tag]), flush=True)
        self._graphs["_latent"] = (G, {k: row_norm(v) for k, v in G.items()}, stats)
        return self._graphs["_latent"]


def propagate(s0, T, beta, a, S=50, hops=3):
    """r = s0 + beta * sum_{k=1..hops} a^{k-1} T^k s_seed, seeds = top-S of s0 (shifted positive)."""
    if T is None or beta == 0:
        return s0
    idx = np.argpartition(-s0, S)[:S + 1]
    vals = s0[idx]
    floor = vals.min()
    seed = np.zeros_like(s0)
    seed[idx] = vals - floor
    out, v = np.zeros_like(s0), seed
    for k in range(hops):
        v = T @ v
        out += (a ** k) * v
    return s0 + beta * out


def combo(G, names):
    if not names:
        return None
    T = sum(G[n] for n in names)
    return row_norm(T)


T_SETS = [(), ("knn",), ("key",), ("succ",), ("knn", "key"), ("key", "succ"), ("knn", "succ"), ("knn", "key", "succ")]
BETAS = [0.1, 0.3, 1.0, 3.0]
DECAYS = [0.0, 0.5, 1.0]
# set before scoring (amendment 8) from a label-free diagnostic on MuSiQue spans only: theta where a span's neighbours
# are mostly the same normalized key string (no task labels). ctx12 = the last layer (pooled into the embedding).
LATENT_THETAS = {"iso": [0.999, 0.95, 0.9, 0.85], "ctx1": [0.9, 0.85, 0.8], "ctx3": [0.85, 0.8, 0.7],
                 "ctx6": [0.85, 0.8, 0.7], "ctx12": [0.8, 0.7], "ctx12r": [0.6, 0.5]}


class NoFit(Exception):
    """No fit tasks: selection impossible without tuning on the test split (amendment 8 removes that fallback)."""


# ---------------------------------------------------------------- P2
def p2(corpora, encoders):
    results = {}
    for name in corpora:
        for enc in encoders:
            if not is_panel(name) and not (ENC / name / enc / "meta.json").exists():
                continue
            c = Ctx(name, enc)
            Q = c.E["queries"]
            res = dict(info=c.info, binding=c.meta.get("binding"), metric={}, operators={}, lowrank={})
            fit = [i for i, t in enumerate(c.tasks) if t["split"] == "fit"]
            test = [i for i, t in enumerate(c.tasks) if t["split"] == "test"]
            if not fit:
                res["skipped"] = "no fit tasks after source grouping; selection on test is not allowed (amendment 8)"
                jdump(RES / f"p2_{name}_{enc}.json", res)
                print("p2 SKIP (no fit)", name, enc, flush=True)
                continue
            # (a) metric M: all variants, T off
            best = None
            for kind, param in METRICS:
                if kind == "cca" and c.E["head"] is None:   # D2-v3 caches have no half-view vectors
                    continue
                f = c.metric(kind, param)
                ZM, QM = f(c.E["units"]), f(Q)
                S = QM @ ZM.T
                rk = [group_ranks(S[i], c.tasks[i]["groups"]) for i in range(len(c.tasks))]
                tag = f"{kind}" + (f"(eps={param})" if param else "")
                res["metric"][tag] = dict(fit=summarize([rk[i] for i in fit]) if fit else None,
                                          test=summarize([rk[i] for i in test], [c.flags[i] for i in test]))
                score = res["metric"][tag]["fit"]["R@20"]
                if best is None or score > best[0]:
                    best = (score, tag, kind, param)
            res["metric_selected_on_fit"] = best[1]
            # (b) operators T in the raw space and in the fit-selected metric (M off / M on)
            spaces = [("raw", "raw", None)] + ([(best[1], best[2], best[3])] if best[1] != "raw" else [])
            for it, (mtag, kind, param) in enumerate(spaces):
                it = 1 if it == len(spaces) - 1 else 0      # 1 = the fit-selected metric (raw included)
                f = c.metric(kind, param)
                ZM, QM = f(c.E["units"]), f(Q)
                S = QM @ ZM.T
                G = c.graphs(ZM, mtag)
                res.setdefault("graph_stats", {})[mtag] = G["stats"]
                LG_raw, LG, lstats = c.latent_graphs()
                res["latent_graph_stats"] = lstats
                Gx = dict(G, **LG)
                for names in T_SETS + [(n_,) for n_ in LG]:
                    T = combo(Gx, names)
                    grid = {}
                    for beta in (BETAS if names else [0]):
                        for a in (DECAYS if names else [0]):
                            rk = [group_ranks(propagate(S[i], T, beta, a), c.tasks[i]["groups"])
                                  for i in range(len(c.tasks))]
                            grid[(beta, a)] = rk
                    sel = max(grid, key=lambda k: np.mean([r <= 20 for i in fit for r in grid[k][i]]))
                    rk = grid[sel]
                    if not names:
                        off_rk = rk
                    pair = [(a_ <= 20, b_ <= 20) for i in test for a_, b_ in zip(off_rk[i], rk[i])]
                    res["operators"][f"M={mtag} | T={'+'.join(names) or 'off'}"] = dict(
                        beta=sel[0], decay=sel[1],
                        fit_R20=float(np.mean([r <= 20 for i in fit for r in rk[i]])),
                        test_vs_Toff_at20=dict(gained=int(sum(b_ and not a_ for a_, b_ in pair)),
                                               lost=int(sum(a_ and not b_ for a_, b_ in pair))),
                        test=summarize([rk[i] for i in test], [c.flags[i] for i in test]),
                        all_settings_test_R20={f"{b},{a}": float(np.mean([r <= 20 for i in test for r in grid[(b, a)][i]]))
                                               for b, a in grid})
                # (c0) compressed store, T off: score in a rank-r basis (PCA vs 3 random seeds) -- peer-style control
                if it == 1:   # selected metric (also when it is raw)
                    d = ZM.shape[1]
                    pca = np.linalg.eigh(ZM.T @ ZM)[1][:, ::-1]
                    for rank in (16, 64):
                        bases = [("PCA", pca[:, :rank])] + [
                            (f"random seed{sd}", np.linalg.qr(np.random.default_rng(1000 + sd).standard_normal((d, rank)))[0])
                            for sd in range(3)]
                        for btag, B in bases:
                            Sr = (QM @ B) @ (ZM @ B).T
                            rk = [group_ranks(Sr[i], c.tasks[i]["groups"]) for i in range(len(c.tasks))]
                            res.setdefault("compressed_store", {})[f"rank={rank} {btag}"] = dict(
                                test=summarize([rk[i] for i in test], [c.flags[i] for i in test]))
                # (c) low-rank latent operator L acting on query vectors, fitted in closed form
                if it == 1:   # selected metric (also when it is raw)
                    for names in [("knn",), ("key",), ("knn", "key", "succ")]:
                        T = combo(G, names)
                        TZ = np.asarray(T @ ZM)
                        TkZ = [TZ, np.asarray(T @ TZ), np.asarray(T @ (T @ TZ))]   # per-hop target (codex blocker 5)
                        lam = 1e-3 * len(ZM)
                        L = np.linalg.solve(ZM.T @ ZM + lam * np.eye(ZM.shape[1]), ZM.T @ TZ)
                        fid = float(np.linalg.norm(ZM @ L - TZ) / np.linalg.norm(TZ))
                        Uq, sv, Vt = np.linalg.svd(L)
                        d = ZM.shape[1]
                        pca = np.linalg.eigh(ZM.T @ ZM)[1][:, ::-1]          # label-free corpus PCA basis
                        variants = [(f"rank={d}", L)]
                        for rank in (16, 64):
                            variants.append((f"rank={rank}", (Uq[:, :rank] * sv[:rank]) @ Vt[:rank]))
                            P = pca[:, :rank] @ pca[:, :rank].T
                            variants.append((f"rank={rank} PCA-basis", P @ L @ P))
                            for seed in range(3):                          # matched-rank random controls
                                B = np.linalg.qr(np.random.default_rng(1000 + seed).standard_normal((d, rank)))[0]
                                P = B @ B.T
                                variants.append((f"rank={rank} random-basis seed{seed}", P @ L @ P))
                        for vtag, Lr in variants:
                            best_lr = None
                            for beta in BETAS:
                                for a in DECAYS:
                                    rks = []
                                    for i in range(len(c.tasks)):
                                        q, acc, v = QM[i], np.zeros(ZM.shape[1]), QM[i]
                                        for k in range(3):
                                            v = Lr @ v            # Z L ~ T Z, so L^k q is the k-hop latent query
                                            acc += (a ** k) * v
                                        rks.append(group_ranks(S[i] + beta * (ZM @ acc), c.tasks[i]["groups"]))
                                    sc = np.mean([r <= 20 for i in fit for r in rks[i]])
                                    if best_lr is None or sc > best_lr[0]:
                                        best_lr = (sc, beta, a, rks)
                            _, beta, a, rks = best_lr
                            res["lowrank"][f"L[{'+'.join(names)}] {vtag}"] = dict(
                                rel_fit_error=float(np.linalg.norm(ZM @ Lr - TZ) / np.linalg.norm(TZ)),
                                rel_fit_error_per_hop=[float(np.linalg.norm(ZM @ np.linalg.matrix_power(Lr, h + 1) - TkZ[h])
                                                             / (np.linalg.norm(TkZ[h]) + 1e-12)) for h in range(3)],
                                rel_fit_error_fullrank_L=fid, beta=beta, decay=a,
                                test=summarize([rks[i] for i in test], [c.flags[i] for i in test]))
                        # linear sparse comparator: T applied to the FULL s0 (what L approximates)
                        best_lin = None
                        for beta in BETAS:
                            for a in DECAYS:
                                rks = []
                                for i in range(len(c.tasks)):
                                    v, acc = S[i], np.zeros(len(ZM))
                                    for k in range(3):
                                        v = T @ v
                                        acc += (a ** k) * v
                                    rks.append(group_ranks(S[i] + beta * acc, c.tasks[i]["groups"]))
                                sc = np.mean([r <= 20 for i in fit for r in rks[i]])
                                if best_lin is None or sc > best_lin[0]:
                                    best_lin = (sc, beta, a, rks)
                        _, beta, a, rks = best_lin
                        res["lowrank"][f"sparse T[{'+'.join(names)}] linear on full s0"] = dict(
                            beta=beta, decay=a, test=summarize([rks[i] for i in test], [c.flags[i] for i in test]))
            results[f"{name}|{enc}"] = res
            jdump(RES / f"p2_{name}_{enc}.json", res)
            print("p2 done", name, enc, flush=True)
    return results


# ---------------------------------------------------------------- P3
def best_config(name, enc):
    """Fit-selected metric and the fit-selected best operator set from P2 results."""
    r = json.loads((RES / f"p2_{name}_{enc}.json").read_text(encoding="utf8"))
    if "skipped" in r:
        return None, r, {}
    mtag = r["metric_selected_on_fit"]
    ops = {k: v for k, v in r["operators"].items() if k.startswith(f"M={mtag} |")
           and "lkey" not in k and "shuf" not in k}        # P3/P4 use the frozen explicit operator family
    return mtag, r, ops


def parse_mtag(mtag):
    m = re.match(r"(\w+)(?:\(eps=([\d.]+)\))?", mtag)
    return m.group(1), (float(m.group(2)) if m.group(2) else None)


def kmeans(X, k, seed=0):
    import faiss
    km = faiss.Kmeans(X.shape[1], k, niter=20, seed=seed, verbose=False, spherical=False)
    km.train(np.ascontiguousarray(X, dtype=np.float32))
    _, a = km.index.search(np.ascontiguousarray(X, dtype=np.float32), 1)
    return a.ravel()


def region_bounds(ZM, assign, rank):
    regions = []
    for r in np.unique(assign):
        ids = np.where(assign == r)[0]
        X = ZM[ids]
        c = X.mean(0)
        D = X - c
        R = float(np.linalg.norm(D, axis=1).max())
        reg = dict(ids=ids, c=c, R=R)
        if rank:
            rr = min(rank, len(ids))
            _, _, Vt = np.linalg.svd(D, full_matrices=False)
            U = Vt[:rr].T
            Y = D @ U
            res = D - Y @ U.T
            reg.update(U=U, lo=Y.min(0), hi=Y.max(0), Rres=float(np.linalg.norm(res, axis=1).max()))
        regions.append(reg)
    return regions


def ub(reg, q, kind):
    base = float(q @ reg["c"])
    if kind == "centroid":
        return base
    if kind == "sphere":
        return base + float(np.linalg.norm(q)) * reg["R"]
    qt = q @ reg["U"]
    box = float(np.maximum(qt * reg["lo"], qt * reg["hi"]).sum())
    qperp = float(np.linalg.norm(q - reg["U"] @ qt))
    return base + box + qperp * reg["Rres"]


def sparse_prop(T_csc, s0_top_idx, s0_top_val, beta, a, hops=3):
    """propagate() restricted to the seed support: identical values, cost = graph entries touched (no unit scan)."""
    import scipy.sparse as sp
    n = T_csc.shape[0]
    floor = s0_top_val.min()
    v = sp.csc_matrix((s0_top_val - floor, (s0_top_idx, np.zeros(len(s0_top_idx), int))), shape=(n, 1))
    out = sp.csc_matrix((n, 1))
    touched = 0
    for k in range(hops):
        touched += int(sum(T_csc.indptr[r + 1] - T_csc.indptr[r] for r in v.indices))
        v = T_csc @ v
        out = out + (a ** k) * v
    out = out.tocoo()
    return out.row, beta * out.data, touched


def bound_cost(kind, d, r):
    return d + 1 if kind == "sphere" else d * (r + 2) + r


def bb_task(q, ZM, regs, reg_of, rank, T_csc, beta, a, delta, tau_fixed, S=50):
    """Best-first branch and bound with no full scan. Stage A (T on): exact top-(S+1) of s0 (the propagation
    seeds) by region bounds. Stage B: regions in descending (score bound + exact max of the sparse propagated
    term) order; stop when the next bound < tau_run = best_so_far - delta (or the fixed tau). Sound: best_so_far
    equals the true top1 at termination, so every unit with r >= tau lies in a visited region."""
    import heapq
    n, d = ZM.shape
    bk = "sphere" if rank == 0 else "sub"
    nb = np.array([ub(reg, q, bk) for reg in regs])
    flops = len(regs) * bound_cost(bk, d, rank)
    s0 = {}

    def score(j):
        ids = regs[j]["ids"]
        new = [int(u) for u in ids if int(u) not in s0]
        if new:
            s0.update(zip(new, (ZM[new] @ q).tolist()))
    prop = {}
    if T_csc is not None and beta:
        heap, K = [], S + 1
        for j in np.argsort(-nb, kind="stable"):
            if len(heap) == K and nb[j] < heap[0]:
                break
            score(j)
            for u in regs[j]["ids"]:
                x = s0[int(u)]
                if len(heap) < K:
                    heapq.heappush(heap, x)
                elif x > heap[0]:
                    heapq.heapreplace(heap, x)
        items = sorted(s0.items(), key=lambda kv: -kv[1])[:K]
        rows, vals, touched = sparse_prop(T_csc, np.array([u for u, _ in items]), np.array([x for _, x in items]),
                                          beta, a)
        prop = dict(zip(rows.tolist(), vals.tolist()))
        flops += touched * 2
    pmax = np.zeros(len(regs))
    for u, x in prop.items():
        j = reg_of[u]
        pmax[j] = max(pmax[j], x)
    bnd = nb + pmax
    best = max((x + prop.get(u, 0.0) for u, x in s0.items()), default=-np.inf)
    for j in np.argsort(-bnd, kind="stable"):
        tau_run = tau_fixed if tau_fixed is not None else best - delta
        if bnd[j] < tau_run:
            break
        score(j)
        best = max(best, max(s0[int(u)] + prop.get(int(u), 0.0) for u in regs[j]["ids"]))
    tau_run = tau_fixed if tau_fixed is not None else best - delta
    flops += len(s0) * d
    kept = {u for u, x in s0.items() if x + prop.get(u, 0.0) >= tau_run}
    return kept, len(s0), flops, best, tau_run


def p3(corpora, encoders):
    """Amendment 8 (codex blocker 5): P3 now SKIPS. Each test query runs bb_task(); only units in visited regions
    are scored and the propagated term is computed sparsely from the seeds. The full exact scan is computed
    separately as evaluation ground truth only (soundness check, recall), and for the offline fit-split margin
    calibration, never inside the per-query method."""
    out = {}
    for name in corpora:
        for enc in encoders:
            if not (RES / f"p2_{name}_{enc}.json").exists():
                continue
            mtag, r2, ops = best_config(name, enc)
            if mtag is None:
                continue
            c = Ctx(name, enc)
            kind, param = parse_mtag(mtag)
            f = c.metric(kind, param)
            ZM, QM = f(c.E["units"]), f(c.E["queries"])
            S = QM @ ZM.T                                   # evaluation ground truth + fit calibration only
            G = c.graphs(ZM, mtag)
            op_name = max(ops, key=lambda k: ops[k]["fit_R20"])
            names = tuple(op_name.split("T=")[1].split("+")) if "T=off" not in op_name else ()
            beta, decay = ops[op_name]["beta"], ops[op_name]["decay"]
            T = combo(G, names)
            T_csc = T.tocsc() if T is not None else None
            n, d = ZM.shape
            fit = [i for i, t in enumerate(c.tasks) if t["split"] == "fit"]
            tests = [i for i, t in enumerate(c.tasks) if t["split"] == "test"]
            res = dict(metric=mtag, operator=op_name, n_units=n, dim=d, full_scan_flops=n * d, rows=[],
                       method="best-first branch and bound; no full scan (amendment 8)")
            per, gap_fit = [], []
            for i, t in enumerate(c.tasks):
                s0 = S[i]
                prop = propagate(s0, T, beta, decay) - s0
                rr = s0 + prop
                gold = [float(rr[g["units"]].max()) for g in t["groups"]]
                per.append((prop, rr, gold))
                if i in fit:
                    gap_fit += [float(rr.max()) - g for g in gold]
            deltas = {"100%": float(np.max(gap_fit)), "99%": float(np.percentile(gap_fit, 99))}
            res["calibrated_margin_delta(fit)"] = deltas
            for leaf in (16, 64, 256):
                k = max(2, n // leaf)
                t0 = time.time()
                assign = kmeans(ZM, k)
                tb = time.time() - t0
                regs_by_rank = {0: region_bounds(ZM, assign, 0), 8: region_bounds(ZM, assign, 8),
                                32: region_bounds(ZM, assign, 32)}
                reg_of = np.empty(n, np.int64)          # unit -> compact region index (fixes raw Faiss-id indexing)
                for j, reg in enumerate(regs_by_rank[0]):
                    reg_of[reg["ids"]] = j
                for target, delta in list(deltas.items()) + [("oracle per-task tau=min gold score", None)]:
                    row = dict(leaf_target=leaf, regions=len(regs_by_rank[0]), kmeans_requested=k,
                               kmeans_s=round(tb, 2), recall_target=target)
                    exact_keep, rec_exact = [], []
                    acc = defaultdict(list)
                    t_bb = 0.0
                    for i in tests:
                        prop, rr, gold = per[i]
                        tau = float(rr.max()) - delta if delta is not None else min(gold) - 1e-6
                        exact_keep.append(float(np.mean(rr >= tau)))
                        rec_exact.append(np.mean([gg >= tau for gg in gold]))
                        truth = set(np.nonzero(rr >= tau)[0].tolist())
                        for bk, rank in (("sphere", 0), ("subspace r=8", 8), ("subspace r=32", 32)):
                            t1 = time.time()
                            kept, scored, flops, best, tau_run = bb_task(
                                QM[i], ZM, regs_by_rank[rank], reg_of, rank, T_csc, beta, decay,
                                delta, None if delta is not None else tau)
                            t_bb += time.time() - t1
                            acc[bk].append(dict(
                                scored_frac=scored / n, flop_frac=flops / (n * d),
                                recall=np.mean([bool(set(g["units"]) & kept) for g in c.tasks[i]["groups"]]),
                                sound=(kept == truth) and abs(best - float(rr.max())) < 1e-4))
                    # centroid scoring heuristic (not sound): skip regions whose centroid score + prop max < tau_c
                    regs = regs_by_rank[0]
                    C = np.stack([reg["c"] for reg in regs])
                    cgap = []
                    for i in fit:
                        prop, rr, gold = per[i]
                        pm = np.zeros(len(regs)); np.maximum.at(pm, reg_of, prop)
                        cs = C @ QM[i] + pm
                        for g in c.tasks[i]["groups"]:
                            cgap.append(cs.max() - max(cs[reg_of[u]] for u in g["units"]))
                    dc = float(np.percentile(cgap, 99)) if target == "99%" else float(np.max(cgap))
                    for i in tests:
                        prop, rr, gold = per[i]
                        pm = np.zeros(len(regs)); np.maximum.at(pm, reg_of, prop)
                        cs = C @ QM[i] + pm
                        kept_u = (cs >= cs.max() - dc)[reg_of]
                        acc["centroid scoring (heuristic)"].append(dict(
                            scored_frac=float(kept_u.mean()),
                            flop_frac=(len(regs) * (d + 1) + kept_u.sum() * d) / (n * d),
                            recall=np.mean([bool(kept_u[g["units"]].any()) for g in c.tasks[i]["groups"]]), sound=None))
                    row["exact_scan_kept_frac"] = float(np.mean(exact_keep))
                    row["exact_scan_test_recall"] = float(np.mean(rec_exact))
                    row["bb_python_wall_s_total"] = round(t_bb, 2)
                    for bk, v in acc.items():
                        sf = float(np.mean([x["scored_frac"] for x in v]))
                        row[bk] = dict(scored_frac=sf, skip_frac=1 - sf,
                                       flop_frac_vs_full_scan=float(np.mean([x["flop_frac"] for x in v])),
                                       test_recall_of_groups=float(np.mean([x["recall"] for x in v])),
                                       unsound_tasks=(None if v[0]["sound"] is None
                                                      else int(sum(not x["sound"] for x in v))))
                    res["rows"].append(row)
                    print(name, enc, json.dumps(row), flush=True)
            out[f"{name}|{enc}"] = res
            jdump(RES / f"p3_{name}_{enc}.json", res)
    return out


# ---------------------------------------------------------------- P4
def p4(corpora, encoders, budget=100):
    out = {}
    for name in corpora:
        for enc in encoders:
            if not (RES / f"p2_{name}_{enc}.json").exists():
                continue
            mtag, r2, ops = best_config(name, enc)
            if mtag is None:
                continue
            c = Ctx(name, enc)
            kind, param = parse_mtag(mtag)
            f = c.metric(kind, param)
            ZM, QM = f(c.E["units"]), f(c.E["queries"])
            NM = f(c.E["needs"]) if len(c.E["needs"]) else None
            S = QM @ ZM.T
            G = c.graphs(ZM, mtag)
            op_name = max(ops, key=lambda k: ops[k]["fit_R20"])
            names = tuple(op_name.split("T=")[1].split("+")) if "T=off" not in op_name else ()
            beta, decay = ops[op_name]["beta"], ops[op_name]["decay"]
            T = combo(G, names)
            unit_group = []
            res = dict(metric=mtag, operator=op_name, budget=budget, binding=c.meta.get("binding"),
                       orderings={}, stopping={}, anatomy={})
            traces = defaultdict(dict)   # ordering -> task -> dict
            for i, t in enumerate(c.tasks):
                rr = propagate(S[i], T, beta, decay)
                gid = {}
                for gi, g in enumerate(t["groups"]):
                    for u in g["units"]:
                        gid.setdefault(u, []).append(gi)
                cand = np.argsort(-rr)[:2000]       # orderings choose among the top-2000 by propagated score
                Zc = ZM[cand]
                for oname in ("plain", "mmr0.7", "residual", "residual+T"):
                    read, found, first_full = [], set(), None
                    res_norm, scores_at = [], []
                    basis = np.zeros((0, ZM.shape[1]))
                    qres = QM[i].copy()
                    avail = np.ones(len(cand), bool)
                    maxsim = np.full(len(cand), -1.0)
                    for step in range(budget):
                        if oname == "plain":
                            sc = rr[cand]
                        elif oname.startswith("mmr"):
                            lam = 0.7
                            sc = lam * rr[cand] - (1 - lam) * np.where(maxsim < -0.5, 0, maxsim)
                        elif oname == "residual":
                            sc = Zc @ qres
                        else:
                            sc = Zc @ qres + (rr[cand] - S[i][cand])
                        sc = np.where(avail, sc, -np.inf)
                        j = int(np.argmax(sc))
                        scores_at.append(float(rr[cand[j]]))
                        avail[j] = False
                        u = int(cand[j])
                        read.append(u)
                        maxsim = np.maximum(maxsim, Zc @ ZM[u])
                        v = ZM[u] - basis.T @ (basis @ ZM[u]) if len(basis) else ZM[u].copy()
                        nv = np.linalg.norm(v)
                        if nv > 1e-6:
                            basis = np.vstack([basis, v / nv])
                        qres = QM[i] - basis.T @ (basis @ QM[i])
                        res_norm.append(float(np.linalg.norm(qres) / np.linalg.norm(QM[i])))
                        for gi in gid.get(u, []):
                            found.add(gi)
                        if first_full is None and len(found) == len(t["groups"]):
                            first_full = step + 1
                    traces[oname][i] = dict(read=read, first_full=first_full, res_norm=res_norm,
                                            scores=scores_at, found_at=[min([k + 1 for k, u in enumerate(read)
                                                                             if u in set(g["units"])] or [None])
                                                                        if any(u in set(g["units"]) for u in read) else None
                                                                        for g in t["groups"]])
            test = [i for i, t in enumerate(c.tasks) if t["split"] == "test"]
            fit = [i for i, t in enumerate(c.tasks) if t["split"] == "fit"]
            for oname, tr in traces.items():
                ff = [tr[i]["first_full"] for i in test]
                allg = [fa for i in test for fa in tr[i]["found_at"]]
                res["orderings"][oname] = {
                    "tasks_complete_within_budget": float(np.mean([x is not None for x in ff])),
                    "reads_to_100pct_median(complete only)": float(np.median([x for x in ff if x])) if any(ff) else None,
                    "reads_to_100pct_mean(incomplete=budget)": float(np.mean([x or budget for x in ff])),
                    **{f"group_recall@{k}": float(np.mean([fa is not None and fa <= k for fa in allg])) for k in (10, 20, 50, 100)}}
            # stopping rules on the plain and residual orderings
            for oname in ("plain",):   # residual-norm stopping arm STOPPED (sentinel 20261201T0701Z item 10)
                tr = traces[oname]
                rules = {}
                for dl in (0.05, 0.1, 0.15, 0.2, 0.3):
                    rules[f"score<top1-{dl}"] = lambda i, dl=dl: next((k for k, x in enumerate(tr[i]["scores"]) if x < tr[i]["scores"][0] - dl), budget)
                for kf in (5, 10, 20, 30, 40, 50, 75, 90, 100):
                    rules[f"fixed_{kf}"] = lambda i, kf=kf: kf
                table = {}
                for rn, rule in rules.items():
                    rows = {}
                    for split, ids in (("fit", fit), ("test", test)):
                        stops = [rule(i) for i in ids]
                        false = [(tr[i]["first_full"] is None or stops[n_] < tr[i]["first_full"]) for n_, i in enumerate(ids)]
                        reach = [tr[i]["first_full"] is not None for i in ids]
                        false_reach = [stops[n_] < tr[i]["first_full"] for n_, i in enumerate(ids) if tr[i]["first_full"]]
                        rec = [np.mean([fa is not None and fa <= stops[n_] for fa in tr[i]["found_at"]]) for n_, i in enumerate(ids)]
                        rows[split] = dict(mean_reads=float(np.mean(stops)),
                                           false_stop_rate_all=float(np.mean(false)),
                                           false_stop_rate_among_completable=float(np.mean(false_reach)) if false_reach else None,
                                           group_recall_at_stop=float(np.mean(rec)))
                    table[rn] = rows
                res["stopping"][oname] = table
            # miss anatomy at B=20 on the plain ordering
            A_all = (G["raw"]["key"] + G["raw"]["knn"] + G["raw"]["succ"]).tocsr()
            counts = Counter()
            gidx = 0
            need_ptr = {}
            k_ = 0
            for i, t in enumerate(c.tasks):
                for gi, g in enumerate(t["groups"]):
                    need_ptr[(i, gi)] = k_
                    k_ += 1
            for i in test:
                tr = traces["plain"][i]
                read20 = tr["read"][:20]
                r1 = np.unique(A_all[read20].indices) if read20 else np.array([], int)
                reach1 = set(r1.tolist())
                reach = reach1 | set(A_all[r1].indices.tolist())
                counts["_reach1_frac_sum"] += len(reach1) / len(ZM)
                counts["_reach2_frac_sum"] += len(reach) / len(ZM)
                counts["_tasks"] += 1
                for gi, g in enumerate(c.tasks[i]["groups"]):
                    fa = tr["found_at"][gi]
                    if fa is not None and fa <= 20:
                        counts["found"] += 1
                        continue
                    isC = any(u in reach for u in g["units"])
                    if any(u in reach1 for u in g["units"]):
                        counts["C1 (1-hop subset of C)"] += 1
                    isN = None
                    if NM is not None and g.get("need"):
                        ns = NM[need_ptr[(i, gi)]] @ ZM.T
                        isN = min(group_ranks(ns, [g])) <= 20
                    if isN:
                        counts["N_any (oracle need finds it, regardless of C)"] += 1
                    lab = "C" if isC else ("N" if isN else ("S" if isN is not None else "S_or_N(no need text)"))
                    counts[lab] += 1
                    if isC and isN:
                        counts["C&N overlap"] += 1
            nt = max(1, counts.pop("_tasks"))
            res["anatomy"] = dict(counts)
            res["anatomy"]["chance_reach1_frac"] = counts["_reach1_frac_sum"] / nt
            res["anatomy"]["chance_reach2_frac"] = counts["_reach2_frac_sum"] / nt
            for k_ in ("_reach1_frac_sum", "_reach2_frac_sum"):
                res["anatomy"].pop(k_, None)
            res["anatomy"]["definition"] = ("missed@20 by plain ordering; C = a unit of the group lies within 2 hops "
                                            "(key+knn+succ graph) of the 20 reads (C1: 1 hop); N = not C and the "
                                            "oracle need text (curator fact statement / MuSiQue sub-question with "
                                            "prior answers substituted; diagnostic only) ranks it in top-20; S = rest")
            out[f"{name}|{enc}"] = res
            jdump(RES / f"p4_{name}_{enc}.json", res)
            print("p4 done", name, enc, json.dumps(res["orderings"]), flush=True)
    return out


def p4x(corpora, encoders, first=20):
    """POST-HOC (after P4 anatomy was seen): matched-budget test of 1-hop graph expansion of the first reads.
    Reads = plain top-`first` of the propagated score. Expansion set X = 1-hop neighbours (key+knn+succ, raw
    adjacency) of the reads, minus reads; m = |X|. Compare evidence groups first found in X against groups found
    in plain ranks first+1 .. first+m (same number of extra reads), and against X ordered by score truncated to
    budgets 20/50/100."""
    out = {}
    for name in corpora:
        for enc in encoders:
            if not (RES / f"p2_{name}_{enc}.json").exists():
                continue
            mtag, r2, ops = best_config(name, enc)
            if mtag is None:
                continue
            c = Ctx(name, enc)
            f = c.metric(*parse_mtag(mtag))
            ZM, QM = f(c.E["units"]), f(c.E["queries"])
            S = QM @ ZM.T
            G = c.graphs(ZM, mtag)
            op_name = max(ops, key=lambda k: ops[k]["fit_R20"])
            names = tuple(op_name.split("T=")[1].split("+")) if "T=off" not in op_name else ()
            T = combo(G, names)
            ops_ = ops[op_name]
            A_all = (G["raw"]["key"] + G["raw"]["knn"] + G["raw"]["succ"]).tocsr()
            acc = Counter()
            ms = []
            for i, t in enumerate(c.tasks):
                if t["split"] != "test":
                    continue
                rr = propagate(S[i], T, ops_["beta"], ops_["decay"])
                order = np.argsort(-rr, kind="stable")
                read = order[:first]
                X = np.setdiff1d(np.unique(A_all[read].indices), read)
                m = len(X)
                ms.append(m)
                Xo = X[np.argsort(-rr[X], kind="stable")]
                plain_next = set(order[first:first + m].tolist())
                for g in t["groups"]:
                    gu = set(g["units"])
                    if gu & set(read.tolist()):
                        acc["found_in_reads"] += 1
                        continue
                    acc["missed"] += 1
                    acc["expansion_X(m)"] += bool(gu & set(X.tolist()))
                    acc["plain_next_m"] += bool(gu & plain_next)
                    for b in (20, 50, 100):
                        acc[f"X_top{b}_by_score"] += bool(gu & set(Xo[:b].tolist()))
                        acc[f"plain_next_{b}"] += bool(gu & set(order[first:first + b].tolist()))
            res = dict(acc, operator=op_name, metric=mtag, first=first, m_median=float(np.median(ms)),
                       m_mean=float(np.mean(ms)), n_units=len(ZM), posthoc=True)
            out[f"{name}|{enc}"] = res
            jdump(RES / f"p4x_{name}_{enc}.json", res)
            print("p4x", name, enc, json.dumps(res), flush=True)
    return out


# ---------------------------------------------------------------- P6 (scale; 4 threads)
def p6(enc="bge-small", hold=1000):
    import psutil
    import threading
    import scipy.sparse as sp
    proc = psutil.Process()
    peak = [0]
    stop = [False]

    def watch():
        while not stop[0]:
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.2)
    threading.Thread(target=watch, daemon=True).start()
    rep = {}
    t0 = time.time()
    units, tasks, succ, info = load_corpus("icici")
    rep["load_units_s"] = round(time.time() - t0, 1)
    rng = np.random.default_rng(0)
    n = len(units)
    if (ENC / "icici" / enc / "meta.json").exists():
        E, meta = load_enc("icici", enc)
        rep["encode"] = {k: meta[k] for k in ("units", "dim", "unit_encode_s", "units_per_s", "total_s", "peak_vram_gb")}
        rep["vectors"] = "real"
    else:   # GPU encode still queued behind the reader: content-independent costs on seeded synthetic unit vectors
        Zs = rng.standard_normal((n, 384), dtype=np.float32)
        E = dict(units=Zs / np.linalg.norm(Zs, axis=1, keepdims=True))
        rep["vectors"] = "SYNTHETIC gaussian d=384 (timings/RAM/storage only; text-derived key graph is real)"
    held = np.sort(rng.choice(n, hold, replace=False))
    base = np.setdiff1d(np.arange(n), held)
    docs = np.unique([u["doc"] for u in units], return_inverse=True)[1]
    Z = E["units"]
    timings = {}
    t0 = time.time(); mu = Z[base].mean(0); C = np.cov((Z[base] - mu).T); lam, U = np.linalg.eigh(C)
    S1, S2 = Z[base].astype(np.float64).sum(0), Z[base].astype(np.float64).T @ Z[base].astype(np.float64)
    timings["metric_fit_s"] = time.time() - t0
    W = U @ np.diag(1 / np.sqrt(lam + 0.1 * lam.mean())) @ U.T
    ZM = (Z - mu) @ W
    ZM /= np.linalg.norm(ZM, axis=1, keepdims=True)
    ZM = ZM.astype(np.float32)
    t0 = time.time(); Ak, X, vocab = key_graph([units[i] for i in base], docs[base]); timings["key_graph_s"] = time.time() - t0
    t0 = time.time()
    import faiss
    faiss.omp_set_num_threads(4)
    index = faiss.IndexFlatIP(ZM.shape[1]); index.add(ZM[base])
    Dk, Ik = index.search(ZM[base], 30)
    timings["knn_exact_flat_s"] = time.time() - t0
    t0 = time.time(); assign = kmeans(ZM[base], max(2, len(base) // 64)); timings["kmeans_leaf64_s"] = time.time() - t0
    t0 = time.time(); regs = region_bounds(ZM[base], assign, 8); timings["region_bounds_r8_s"] = time.time() - t0
    rep["build_s"] = {k: round(v, 1) for k, v in timings.items()}
    rep["storage_bytes"] = dict(Z_fp16=int(Z.nbytes // 2), metric=int(W.nbytes), knn_top10_csr=int(len(base) * 10 * 8),
                                key_graph_csr=int(Ak.data.nbytes + Ak.indices.nbytes + Ak.indptr.nbytes),
                                key_incidence=int(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes),
                                regions_r8=int(sum(r["c"].nbytes + r["U"].nbytes + r["lo"].nbytes * 2 + 16 for r in regs)),
                                corpus_text_chars=info["chars"])
    # incremental add of the held units
    inc = {}
    t0 = time.time()
    # amendment 8: sufficient-statistics update, O(hold d^2); was a full O(N d^2) product multiplied by zero
    m = len(base); Zh = Z[held].astype(np.float64)
    S1 = S1 + Zh.sum(0); S2 = S2 + Zh.T @ Zh
    m2 = m + hold
    mu2 = S1 / m2
    C2 = (S2 - m2 * np.outer(mu2, mu2)) / (m2 - 1)
    inc["cov_update_s"] = time.time() - t0
    Cfull = np.cov((Z - Z.mean(0)).T)
    inc["cov_update_rel_err"] = float(np.linalg.norm(C2 - Cfull) / np.linalg.norm(Cfull))
    t0 = time.time()
    Dh, Ih = index.search(ZM[held], 30)              # new units' neighbours
    index.add(ZM[held])
    # amendment 8: reverse-neighbour repair -- an inserted unit enters an existing unit's top-30 list when it beats
    # that list's 30th score (lists of base units are Dk/Ik, base-local ids; held unit j gets id len(base)+j)
    rev = 0
    for j in range(hold):
        for s_, t_ in zip(Dh[j], Ih[j]):
            if t_ < len(base) and s_ > Dk[t_, -1]:
                pos = np.searchsorted(-Dk[t_], -s_)
                Dk[t_] = np.insert(Dk[t_], pos, s_)[:30]; Ik[t_] = np.insert(Ik[t_], pos, len(base) + j)[:30]
                rev += 1
    inc["knn_insert_s"] = time.time() - t0
    inc["knn_reverse_updates"] = rev
    Dk2, Ik2 = index.search(np.vstack([ZM[base], ZM[held]]), 30)
    inc["knn_lists_exact_after_insert_frac"] = float(np.mean(np.sort(Ik2[:len(base)], 1) == np.sort(Ik, 1)))
    t0 = time.time()
    leaf_c = np.stack([r["c"] for r in regs])
    la = np.argmax(ZM[held] @ leaf_c.T, 1)
    for j, h in enumerate(held):
        r = regs[la[j]]
        d = ZM[h] - r["c"]; y = d @ r["U"]
        r["lo"] = np.minimum(r["lo"], y); r["hi"] = np.maximum(r["hi"], y)
        r["Rres"] = max(r["Rres"], float(np.linalg.norm(d - r["U"] @ y)))
        r["R"] = max(r["R"], float(np.linalg.norm(d)))
        r["ids"] = np.append(r["ids"], base.size + j)
    inc["region_bound_update_s"] = time.time() - t0
    # soundness check of updated bounds on 50 random queries
    allZ = np.vstack([ZM[base], ZM[held]])
    viol = 0
    for _ in range(50):
        q = allZ[rng.integers(len(allZ))] + 0.3 * rng.standard_normal(allZ.shape[1]).astype(np.float32)
        q /= np.linalg.norm(q)
        for r in regs:
            b = ub(r, q, "sub")
            viol += int((allZ[r["ids"]] @ q).max() > b + 1e-4)
    inc["bound_violations_after_add"] = viol
    t0 = time.time(); kg2 = key_graph(units, docs); inc["key_graph_full_rebuild_s"] = time.time() - t0
    # removal: units are tombstoned; bounds remain sound (stale-loose); cov downdate
    t0 = time.time()
    rem = held[:hold // 2]
    Zr = Z[rem]
    Zr = Zr.astype(np.float64)
    S1r, S2r = S1 - Zr.sum(0), S2 - Zr.T @ Zr
    m3 = m2 - len(rem)
    mu3 = S1r / m3
    C3 = (S2r - m3 * np.outer(mu3, mu3)) / (m3 - 1)
    inc["cov_downdate_s"] = time.time() - t0
    keep_ids = np.setdiff1d(np.arange(n), rem)
    C3full = np.cov((Z[keep_ids] - Z[keep_ids].mean(0)).T)
    inc["cov_downdate_rel_err"] = float(np.linalg.norm(C3 - C3full) / np.linalg.norm(C3full))
    remset = set((len(base) + np.searchsorted(held, rem)).tolist())
    inc["knn_lists_touching_removed"] = int(sum(bool(remset & set(r.tolist())) for r in Ik))
    rep["incremental_1000_units"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in inc.items()}
    stop[0] = True
    rep["peak_rss_gb"] = round(peak[0] / 1e9, 2)
    rep["n_units"] = n
    rep["threads"] = 4
    jdump(RES / f"p6_icici_{enc}.json", rep)
    print(json.dumps(rep, indent=1))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "encode", "bind", "spans", "p2", "p3", "p4", "p4x", "p6"])
    ap.add_argument("--corpora", default=",".join(CORPORA))
    ap.add_argument("--encoders", default="bge-small,nomic")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "4")
    corpora, encoders = a.corpora.split(","), a.encoders.split(",")
    if a.cmd == "prep":
        for cname in corpora:
            {"dolphin-alex": prep_dolphin, "musique-dev500": prep_musique, "icici": prep_icici}.get(cname, lambda: None)()
    elif a.cmd == "encode":
        encode(corpora, encoders)
    elif a.cmd == "p6":   # timing run: hold the shared CPU timing lock (wait, never steal)
        sys.path.insert(0, str(SUTRA))
        from astra.tools.cpu_lock import try_acquire_cpu_lock, release_cpu_lock
        while not try_acquire_cpu_lock("atlas-ops-p6"):
            print("waiting for cpu_bench lock", flush=True)
            time.sleep(60)
        try:
            p6(encoders[0])
        finally:
            release_cpu_lock()
    else:
        globals()[a.cmd](corpora, encoders)


if __name__ == "__main__":
    main()
