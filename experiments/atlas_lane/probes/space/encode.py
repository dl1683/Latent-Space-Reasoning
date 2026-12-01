"""Queued P1 inference. Persistent cache contains numeric vectors and identity metadata."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "4"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")

import numpy as np
import psutil
import torch

from build_panels import DATA, HERE, HUB, OUT, json_write
REPO = Path.cwd()
sys.path.insert(0, str(REPO))
from astra.tools.thermal_guard import thermal_pace
SPECS = {
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "snowflake": ("Snowflake/snowflake-arctic-embed-s", "e596f507467533e48a2e17c007f0e1dacc837b33"),
    "nomic": ("nomic-ai/nomic-embed-text-v1.5", "e9b6763023c676ca8431644204f50c2b100d9aab"),
    "sonar": (None, None),
    "qwen06": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "qwen17": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "qwenembed": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
}
PANELS = ("musique_eval80", "dolphin_alex", "loong_paper", "icici_rehearsal")
PREFIXES = {
    "bge": ("", "Represent this sentence for searching relevant passages: "),
    "snowflake": ("", "Represent this sentence for searching relevant passages: "),
    "nomic": ("search_document: ", "search_query: "),
    "qwenembed": ("", "Instruct: Given a question or task, retrieve relevant evidence that helps answer it.\nQuery: "),
}
BATCHES = {"bge": 96, "snowflake": 96, "nomic": 64, "sonar": 64,
           "qwen06": 64, "qwen17": 48, "qwenembed": 64}
MAX_TOKENS = 256
OFFSET = 128


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identity(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def verify_freeze(expected):
    path = HERE / "FREEZE.json"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Wrong freeze digest")
    for source, pinned in read_json(path)["sha256"].items():
        if sha256(Path(source).read_bytes()).hexdigest() != pinned:
            raise RuntimeError(f"Input changed after freeze: {source}")


def local_path(arm):
    repo, revision = SPECS[arm]
    if repo is None:
        return REPO / "astra/scratch_archive/sonar-nllb-200-1.3B"
    return HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def load(arm):
    from transformers import AutoModel, AutoTokenizer, M2M100ForConditionalGeneration

    path = local_path(arm)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "right"
    dtype = torch.bfloat16
    if arm == "sonar":
        tok.src_lang = "eng_Latn"
        model = M2M100ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=dtype).model.encoder
    else:
        kwargs = {}
        if arm == "nomic":
            kwargs.update(trust_remote_code=True, code_revision="7710840340a098cfb869c4f65e87cf2b1b70caca")
        model = AutoModel.from_pretrained(path, local_files_only=True, dtype=dtype, **kwargs)
    return tok, model.to("cuda").eval()


def mean_pool(values, mask):
    mask = mask.reshape(*mask.shape, *([1] * (values.ndim - mask.ndim))).float()
    return (values.float() * mask).sum(1) / mask.sum(1).clamp_min(1)


def last_pool(values, mask):
    return values[torch.arange(len(mask), device=values.device), mask.sum(1) - 1].float()


def normalize(x):
    return torch.nn.functional.normalize(x.float(), dim=-1)


def rotate_query(model, q):
    position = torch.tensor([[OFFSET]], device=q.device)
    cos, sin = model.rotary_emb(q, position)
    left, right = q.chunk(2, dim=-1)
    return q * cos + torch.cat((-right, left), dim=-1) * sin


class HeadCapture:
    def __init__(self, model, *, query, keep=None):
        self.query = query
        self.handles = []
        self.values = {}
        self.heads = {}
        self.model = model
        self.keep = keep
        self.mask = None

    def __enter__(self):
        for layer, block in enumerate(self.model.layers):
            attn = block.self_attn
            available = self.model.config.num_attention_heads if self.query else self.model.config.num_key_value_heads
            heads = list(range(available)) if self.keep is None else self.keep.get(layer, [])
            if not heads:
                continue
            self.heads[layer] = heads
            module = attn.q_norm if self.query else attn.k_norm
            self.handles.append(module.register_forward_hook(self.hook(layer, heads)))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()

    def hook(self, layer, heads):
        def capture(_module, _args, tensor):
            pooled = mean_pool(tensor[:, :, heads], self.mask)
            vals = [normalize(pooled)]
            if self.query:
                vals.append(normalize(rotate_query(self.model, pooled)))
            self.values[layer] = torch.stack(vals, dim=1)
        return capture

    def take(self):
        if self.values.keys() != self.heads.keys():
            raise RuntimeError("A head capture hook did not execute")
        result = torch.cat([self.values[layer] for layer in sorted(self.heads)], dim=2)
        self.values.clear()
        return result


@torch.inference_mode()
def encode(arm, tok, model, texts, *, query=False, capture=None):
    prefix = PREFIXES.get(arm, ("", ""))[query]
    order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
    result = {}
    tokens = truncated = 0
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(order), BATCHES[arm]):
        if psutil.virtual_memory().used >= 57.5e9:
            raise MemoryError("Host RAM guard")
        indices = order[start:start + BATCHES[arm]]
        batch = tok([prefix + texts[i] for i in indices], padding=True, truncation=True,
                    max_length=MAX_TOKENS, return_tensors="pt").to("cuda")
        mask = batch["attention_mask"]
        lengths = mask.sum(dim=1)
        tokens += int(lengths.sum())
        truncated += int((lengths == MAX_TOKENS).sum())
        if capture is not None:
            capture.mask = mask
        kwargs = {"use_cache": False} if arm.startswith("qwen") else {}
        output = model(**batch, **kwargs).last_hidden_state
        if capture is not None:
            values = {"head": capture.take()}
        elif arm == "sonar" or arm == "nomic":
            values = {"mean": normalize(mean_pool(output, mask))}
        elif arm.startswith("qwen"):
            values = {"last": normalize(last_pool(output, mask))}
            if arm != "qwenembed":
                values["mean"] = normalize(mean_pool(output, mask))
        else:
            values = {"cls": normalize(output[:, 0])}
        for name, tensor in values.items():
            arr = tensor.to(torch.float16).cpu().numpy()
            if name not in result:
                result[name] = np.empty((len(texts), *arr.shape[1:]), dtype=np.float16)
            result[name][indices] = arr
        thermal_pace(target_c=82, sync_cuda=False)
    if not all(np.isfinite(array).all() for array in result.values()):
        raise RuntimeError("Nonfinite output")
    return result, dict(seconds=time.monotonic() - started, units=len(texts), tokens=tokens,
                        at_token_limit=truncated, peak_allocated=torch.cuda.max_memory_allocated(),
                        peak_reserved=torch.cuda.max_memory_reserved())


def cached(documents, queries, arm, model_identity, producer):
    pair = (identity(documents), identity(queries))
    model_id = identity(model_identity)
    root = DATA / "enc" / arm[0] / arm[1] / identity([pair, model_id])[:22]
    index = root / "meta.json"
    if index.exists():
        meta = read_json(index)
        if meta["input_ids"] != list(pair) or meta["model_id"] != model_id:
            raise ValueError("Stale cache metadata")
        for name, expected in meta["vector_sha256"].items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Damaged vector cache: {name}")
        return root, True
    doc_values, doc_cost, query_values, query_cost = producer()
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for kind, arrays in [("doc", doc_values), ("query", query_values)]:
        for name, arr in arrays.items():
            path = root / f"{kind}-{name}.npy"
            np.save(path, arr, allow_pickle=False)
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    json_write(index, dict(input_ids=pair, model_id=model_id, model_identity=model_identity,
                           vector_sha256=hashes, doc=doc_cost, query=query_cost))
    return root, False


def calibrate(panel, model, tok):
    selected = set(panel["notes"]["fit"])
    fit = [t for t in panel["tasks"] if t["id"] in selected]
    start = time.monotonic()
    with HeadCapture(model, query=False) as docs:
        d, doc_cost = encode("qwen17", tok, model, [u["text"] for u in panel["units"]], capture=docs)
    with HeadCapture(model, query=True) as queries:
        q, query_cost = encode("qwen17", tok, model, [t["question"] for t in fit], query=True, capture=queries)
    all_keys = d["head"][:, 0].astype(np.float32)
    all_query = q["head"][:, 0].astype(np.float32)
    n_q = model.config.num_attention_heads
    n_k = model.config.num_key_value_heads
    pairs = [(layer, head) for layer in sorted(queries.heads) for head in queries.heads[layer]]
    doc_heads = [layer * n_k + head // (n_q // n_k) for layer, head in pairs]
    truth = []
    for task in fit:
        keep = []
        for g in task["groups"]:
            ids = set(g["units"])
            if not ids:
                ids = {u["id"] for u in panel["units"] if u["document_id"] in g["docs"]}
            keep.append(np.array([i for i, u in enumerate(panel["units"]) if u["id"] in ids]))
        truth.append(keep)
    quality = np.zeros(len(pairs))
    # Prefer heads whose top supporting units are sharp on calibration queries.
    for h, kh in enumerate(doc_heads):
        preds = all_query[:, h] @ all_keys[:, kh].T
        order = np.argsort(-preds, axis=1, kind="stable")
        ranks = np.argsort(order, axis=1) + 1
        quality[h] = np.mean([1.0 / ranks[i, group].min()
                              for i, groups in enumerate(truth) for group in groups])
    top = sorted(range(len(pairs)), key=lambda j: (-quality[j], pairs[j]))[:8]
    pair_to_quality = {pairs[j]: float(quality[j]) for j in top}
    return sorted(pair_to_quality), dict(
        tasks=[t["id"] for t in fit], evaluated_heads=len(pairs), doc=doc_cost, query=query_cost,
        selected=[dict(layer=l, query_head=h, reciprocal_rank=pair_to_quality[l, h])
                  for l, h in sorted(pair_to_quality)], seconds=time.monotonic() - start)


def subsets(model, head_pairs):
    q = {}
    k = {}
    groups = model.config.num_attention_heads // model.config.num_key_value_heads
    for layer, h in head_pairs:
        q.setdefault(layer, []).append(h)
        k.setdefault(layer, set()).add(h // groups)
    k = {layer: sorted(keys) for layer, keys in k.items()}
    key_flat = [(layer, h) for layer, keys in sorted(k.items()) for h in keys]
    order = [key_flat.index((layer, h // groups)) for layer, h in head_pairs]
    return q, k, order


def run(arm, expected):
    verify_freeze(expected)
    from astra.tools import gpu_queue

    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    if not os.environ.get("ASTRA_QUEUE_OUTCOME") or not any(
            row and row["worker"] == "main" and row.get("child_pid") in ancestors
            for row in gpu_queue.claim_rows()):
        raise RuntimeError("GPU job requires a main queue claim")
    if psutil.virtual_memory().used >= 57.5e9:
        raise MemoryError("Host RAM guard")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(5.5e9 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    actual = "qwen17" if arm == "heads" else arm
    tok, model = load(actual)
    load_cost = dict(seconds=time.monotonic() - start,
                     peak_reserved=torch.cuda.max_memory_reserved())
    head_pairs = None
    if arm == "heads":
        head_pairs, fit_cost = calibrate(read_json(OUT / "musique_eval80.json"), model, tok)
        json_write(OUT / "head-fit.json", fit_cost)
        q_keep, k_keep, k_order = subsets(model, head_pairs)
    results = {}
    for name in PANELS:
        panel = read_json(OUT / (name + ".json"))
        documents = [u["text"] for u in panel["units"]]
        queries = [t["question"] for t in panel["tasks"]]

        def producer():
            if head_pairs is None:
                dv, dc = encode(actual, tok, model, documents)
                qv, qc = encode(actual, tok, model, queries, query=True)
            else:
                with HeadCapture(model, query=False, keep=k_keep) as capture:
                    dv, dc = encode(actual, tok, model, documents, capture=capture)
                with HeadCapture(model, query=True, keep=q_keep) as capture:
                    qv, qc = encode(actual, tok, model, queries, query=True, capture=capture)
            return dv, dc, qv, qc

        code = sha256(Path(__file__).read_bytes()).hexdigest()
        config = dict(arm=arm, weights=SPECS[actual], code=code, heads=head_pairs,
                      key_order=k_order if head_pairs is not None else None,
                      batch_size=BATCHES[actual], token_limit=MAX_TOKENS)
        path, hit = cached(documents, queries, (name, arm), config, producer)
        results[name] = dict(path=str(path), cache_hit=hit)
        print(arm, name, read_json(path / "meta.json")["doc"], "cache_hit", hit, flush=True)
        # Keep already completed corpus pointers if a subsequent corpus fails.
        json_write(OUT / f"pointer-{arm}-{name}.json", results[name])
        gc.collect()
    json_write(OUT / f"encoding-{arm}.json", dict(arm=arm, model_load=load_cost,
               wall_s=time.monotonic() - start, corpora=results, training_tokens=0))
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(
        f"ran {OUT / ('encoding-' + arm + '.json')}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=[*SPECS, "heads"])
    parser.add_argument("freeze_sha256")
    args = parser.parse_args()
    run(args.arm, args.freeze_sha256)

