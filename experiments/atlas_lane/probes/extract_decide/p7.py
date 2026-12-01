"""P7 source-only extraction and matched propagation controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

from common import (ENTITY_TYPES, HERE, NAMES, RELATION_TYPES, WORK, dense, guard_ram,
                    hard_ram, load, norm, np, partitions, put, require_main_queue, source, verify, verify_models)

BATCH = {"gliner": 12, "glirel": 8, "relex": 8}
LIMIT = 8
THRESHOLD = .5


def best(rows):
    return sorted(rows, key=lambda row: -row["score"])[:LIMIT]


def span_pos(row):
    return row["start"], row["end"]


def capture_slots(module, slots, key, *, inputs=False, selection=None):
    def hook(_, args, out):
        slots[key] = (selection(out) if selection else args if inputs else out)
    module.register_forward_hook(hook)


class Gliner:
    def __init__(self, kind, device):
        from gliner import GLiNER
        self.relex = kind == "relex"
        self.model = GLiNER.from_pretrained(str(WORK / "models" / kind), local_files_only=True,
                                           resize_token_embeddings=True).to(device).eval()
        self.slots = {}
        m = self.model.model
        capture_slots(m.span_rep_layer, self.slots, "span", selection=lambda out: out.detach())
        if self.relex:
            capture_slots(m, self.slots, "out")
            capture_slots(m.pair_rep_layer, self.slots, "pair", selection=lambda out: out.detach())
            self.bound_relex_pairs(m)

    def bound_relex_pairs(self, model):
        import torch
        from gliner.decoding.decoder import TokenDecoder

        original = model.represent_spans
        decoder = TokenDecoder(self.model.config)

        def input_metadata(_, args, kwargs):
            self.slots["decode_metadata"] = kwargs["tokens"], kwargs["id_to_classes"]

        def represent(*args, **kwargs):
            scores, vectors, mask, indices = original(*args, **kwargs)
            tokens, id_to_classes = self.slots.pop("decode_metadata")
            decoded = decoder.decode(tokens, id_to_classes, scores,
                                     flat_ner=True, threshold=THRESHOLD, multi_label=False)
            spans = indices.cpu().tolist()
            valid = mask.cpu().tolist()
            kept_indices = []
            for positions, validity, candidates in zip(spans, valid, decoded, strict=True):
                by_pos = {tuple(pos): i for i, pos in reversed(list(enumerate(positions))) if validity[i]}
                wanted = sorted(candidates, key=lambda span: -span.score)[:LIMIT]
                kept_indices.append(sorted({by_pos[span.start, span.end] for span in wanted}))
            # Preserve original pair order and pointwise scoring on exactly the
            # admitted spans. The upstream pair head needs O(E^2) states.
            kept = torch.zeros((len(decoded), LIMIT), dtype=torch.long, device=vectors.device)
            active = torch.zeros_like(kept, dtype=torch.bool)
            for i, row in enumerate(kept_indices):
                if row:
                    kept[i, :len(row)] = torch.tensor(row, device=vectors.device)
                    active[i, :len(row)] = True
            batch = torch.arange(len(decoded), device=vectors.device)[:, None]
            selected = vectors[batch, kept]
            self.slots["span"] = selected.detach()
            return scores, selected, active, indices[batch, kept]

        model.register_forward_pre_hook(input_metadata, with_kwargs=True)
        model.represent_spans = represent

    def __call__(self, texts):
        _, starts, ends = self.model.prepare_inputs(texts)
        maps = [(dict(zip(a, range(len(a)))), dict(zip(b, range(len(b))))) for a, b in zip(starts, ends)]
        if self.relex:
            entities, relations = self.model.inference(
                texts, ENTITY_TYPES, RELATION_TYPES, threshold=THRESHOLD, batch_size=len(texts))
            model_out = self.slots["out"]
            e_spans = model_out.entity_spans.cpu().numpy()
            pair_indices = model_out.rel_idx.cpu().numpy()
            pair_masks = model_out.rel_mask.cpu().numpy()
        else:
            entities = self.model.inference(texts, ENTITY_TYPES, threshold=THRESHOLD, batch_size=len(texts))
            relations = [[] for _ in texts]
        states = self.slots["span"]
        spans, pairs = [], []
        for i, (els, rels) in enumerate(zip(entities, relations)):
            start, end = maps[i]
            kept = best(els)
            selected = {span_pos(e) for e in kept}
            if self.relex:
                ep = {tuple(p): j for j, p in reversed(list(enumerate(e_spans[i])))}
                ij = {tuple(x): j for j, x in enumerate(pair_indices[i]) if pair_masks[i][j]}
                indices = [(i, ep[start[e["start"]], end[e["end"]]]) for e in kept]
            else:
                indices = [(i, start[e["start"]], end[e["end"]] - start[e["start"]]) for e in kept]
            arr = take(states, indices)
            spans.append(([(e["start"], e["end"], e["label"]) for e in kept], arr))
            relation_rows, pair_rows, seen = [], [], set()
            for r in sorted(rels, key=lambda row: -row["score"]):
                h, t = span_pos(r["head"]), span_pos(r["tail"])
                if h not in selected or t not in selected or h == t or (h, t) in seen:
                    continue
                seen.add((h, t))
                pair_rows.append((i, ij[ep[start[h[0]], end[h[1]]], ep[start[t[0]], end[t[1]]]]))
                relation_rows.append((*h, r["relation"], *t))
                if len(relation_rows) == LIMIT:
                    break
            vec = take(self.slots["pair"], pair_rows) if pair_rows else np.empty((0, 0), np.float16)
            pairs.append((relation_rows, vec))
        self.slots.clear()
        return spans, pairs


def take(tensor, indices):
    if not indices:
        return np.empty((0, tensor.shape[-1]), np.float16)
    return tensor[tuple(zip(*indices))].float().cpu().numpy().astype(np.float16)


class Glirel:
    def __init__(self, device):
        import torch
        from argparse import Namespace
        from glirel import GLiREL

        root = WORK / "models/glirel"
        config = load(root / "glirel_config.json")
        config["model_name"] = str(Path.home() / ".cache/huggingface/hub/models--microsoft--deberta-v3-large/snapshots/64a8c8eab3e352a784c658aef62be1662607476f")
        self.model = GLiREL(Namespace(**config))
        state = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
        # The published checkpoint predates the removal of the Flair wrapper.
        state = {k.replace("token_rep_layer.bert_layer.embedding.model.",
                           "token_rep_layer.bert_layer.model."): v for k, v in state.items()}
        flags = self.model.load_state_dict(state, strict=False, assign=True)
        missing = [x for x in flags.missing_keys if x in dict(self.model.named_parameters())]
        if missing or flags.unexpected_keys:
            raise RuntimeError(f"GLiREL checkpoint mismatch: missing learned {missing}; unexpected {flags.unexpected_keys}")
        self.model.to(device).eval()
        self.slots = {}
        capture_slots(self.model.scorer, self.slots, "re", inputs=True)

    def __call__(self, texts, entities):
        import torch

        output = [([], np.empty((0, 0), np.float16)) for _ in texts]
        batch, subset, char_spans = [], [], []
        for i, (text, (spans, _)) in enumerate(zip(texts, entities)):
            tok = list(re.finditer(r"\w+(?:[-_]\w+)*|\S", text))
            start = {s.start(): j for j, s in enumerate(tok)}
            end = {s.end(): j for j, s in enumerate(tok)}
            by_pos = {(start[a], end[b]): (a, b, label) for a, b, label in spans
                      if a in start and b in end and end[b] < 384}
            if len(by_pos) < 2:
                continue
            batch.append(dict(tokenized_text=[s.group() for s in tok[:384]],
                              ner=[[a, b, label, text[c:d]] for (a, b), (c, d, label) in by_pos.items()]))
            char_spans.append(by_pos)
            subset.append(i)
        if not batch:
            return output
        x = self.model.collate_fn(batch, relation_types=RELATION_TYPES, device=self.model.device)
        logits, *_ = self.model.compute_score(x)
        pair_rep, type_rep = self.slots.pop("re")
        probs, types = logits.sigmoid().max(dim=2)
        for j, i in enumerate(subset):
            pairs = x["relations_idx"][j]
            p = len(pairs)
            valid = pairs.ge(0).flatten(1).all(dim=1).to(probs.device)
            eligible = torch.where((probs[j, :p] > THRESHOLD) & valid)[0]
            ordered = eligible[torch.argsort(-probs[j, eligible], stable=True)[:LIMIT]]
            indices = pairs[ordered.to(pairs.device)].cpu().tolist()
            best_types = types[j, ordered]
            names = list(x["classes_to_id"][j])
            relation_rows = []
            for (hp, tp), k in zip(indices, best_types.cpu().tolist()):
                ha, hb, _ = char_spans[j][tuple(hp)]
                ta, tb, _ = char_spans[j][tuple(tp)]
                relation_rows.append((ha, hb, names[k], ta, tb))
            pair = pair_rep[j, ordered].float().cpu().numpy()
            kind = type_rep[j, best_types].float().cpu().numpy()
            output[i] = (relation_rows, np.concatenate([norm(pair), norm(kind)], axis=1).astype(np.float16))
        return output


def extract(name, model_name, model, args):
    import torch
    from astra.tools.thermal_guard import thermal_pace

    panel = source(name)
    units = panel["units"]
    work = WORK / args.output
    previous = None
    if model_name == "glirel":
        previous = load(work / f"p7_gliner_{name}.json")["spans"]
        if len(previous) != len(units):
            raise ValueError("GLiNER rows and corpus differ")
    records = {"spans": [None] * len(units), "pairs": [None] * len(units)}
    vectors = defaultdict(dict)
    indexes = sorted(range(len(units)), key=lambda i: len(units[i]["text"]))
    work.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    active = 0.0
    for start in range(0, len(indexes), BATCH[model_name]):
        hard_ram()
        thermal_pace(target_c=82)
        ii = indexes[start:start + BATCH[model_name]]
        texts = [units[i]["text"] for i in ii]
        valid = [(i, t) for i, t in zip(ii, texts) if t.strip()]
        tick = time.monotonic()
        if valid:
            valid_ids, valid_texts = map(list, zip(*valid))
            if model_name == "glirel":
                features = {"pairs": model(valid_texts, [(previous[i], None) for i in valid_ids])}
            else:
                spans, pairs = model(valid_texts)
                features = {"spans": spans, "pairs": pairs}
            for slot, rows in features.items():
                for i, (label, vec) in zip(valid_ids, rows, strict=True):
                    if len(label) != len(vec) or not np.isfinite(vec).all():
                        raise ValueError("Invalid extraction row")
                    records[slot][i] = label
                    if label:
                        vectors[slot][i] = vec
        torch.cuda.synchronize()
        active += time.monotonic() - tick
        if start and start % (BATCH[model_name] * 125) == 0:
            print(model_name, name, start, flush=True)
    wall = time.monotonic() - begin
    arrays = {}
    for slot, rows in records.items():
        records[slot] = [r or [] for r in rows]
        arrays[slot] = (np.concatenate([vectors[slot][i] for i in sorted(vectors[slot])])
                        if vectors[slot] else np.empty((0, 0), np.float16))
        if sum(map(len, records[slot])) != len(arrays[slot]):
            raise RuntimeError("Vectors lost alignment")
    cost = dict(units=len(units), wall_s=wall, batch_call_s=active, wall_units_per_s=len(units) / wall,
                batch_call_units_per_s=len(units) / active, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), spans=len(arrays["spans"]), pairs=len(arrays["pairs"]))
    put(work / f"p7_{model_name}_{name}.json", dict(cost=cost, **records))
    np.savez(work / f"p7_{model_name}_{name}.npz", **arrays)
    print(model_name, name, cost, flush=True)


def main_extract(args):
    import torch
    from astra.tools.gpu_guard import gpu_guard

    require_main_queue()
    verify_models(args.manifest, args.arm)
    torch.set_num_threads(4)
    sys.path.insert(0, str(WORK / "deps"))
    guard_ram(10)
    with gpu_guard(5.5, f"atlas-aof-p7-{args.arm}", timeout=40, host_gb=10) as guard:
        start = time.monotonic()
        m = Glirel("cuda") if args.arm == "glirel" else Gliner(args.arm, "cuda")
        print(args.arm, "model load seconds", time.monotonic() - start, flush=True)
        with torch.inference_mode():
            for name in args.corpus or NAMES:
                extract(name, args.arm, m, args)
        print(guard.report(), flush=True)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {WORK / args.output}\n", encoding="utf-8")


def surface(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def data_for(labels, slot, panel):
    owners, keys = [], []
    for i, rows in enumerate(labels):
        body = panel["units"][i]["text"]
        for row in rows:
            owners.append(i)
            if slot == "spans":
                keys.append(surface(body[row[0]:row[1]]))
            else:
                a, b, kind, c, d = row
                keys.append((surface(body[a:b]), surface(kind), surface(body[c:d])))
    return np.asarray(owners, dtype=int), keys


def neighbors(vectors, owners, docs, keys=None, lexical=False):
    import faiss
    from scipy.sparse import csr_matrix

    n = len(docs)
    candidates = [dict() for _ in docs]
    witnesses = {}
    links = 0
    mismatched = 0
    if lexical:
        lookup = defaultdict(list)
        for i, key in enumerate(keys):
            if key:
                lookup[key].append(i)
    elif len(vectors):
        z = np.ascontiguousarray(norm(vectors))
        faiss.omp_set_num_threads(4)
        index = faiss.IndexHNSWFlat(z.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = 64
        index.add(z)
        scores, nn = index.search(z, min(24, len(z)))
    for i, s in enumerate(owners):
        if lexical:
            opts = ((1., j) for j in lookup[keys[i]])
        else:
            opts = zip(scores[i], nn[i])
        used = set()
        for w, j in opts:
            if j < 0 or w <= 0:
                continue
            t = owners[j]
            if docs[t] == docs[s] or t in used:
                continue
            used.add(t)
            if w > candidates[s].get(t, 0.):
                candidates[s][t] = float(w)
                if keys is not None and not lexical:
                    witnesses[s, t] = (i, int(j))
            if len(used) == LIMIT:
                break
    x, y, values = [], [], []
    alias_pairs = []
    for i, row in enumerate(candidates):
        best_edges = sorted(row, key=lambda j: (-row[j], j))[:LIMIT]
        mass = sum(row[j] for j in best_edges)
        for j in best_edges:
            x.append(i)
            y.append(j)
            values.append(row[j] / mass)
            links += 1
            if keys is not None and not lexical:
                a, b = witnesses[i, j]
                if keys[a] != keys[b]:
                    mismatched += 1
                    alias_pairs.append((i, int(j), float(row[j]), keys[a], keys[b]))
    return csr_matrix((values, (x, y)), shape=(n, n), dtype=np.float32), dict(
        links=links, different_surface=mismatched), sorted(alias_pairs, key=lambda row: sha256(f"{row[0]}/{row[1]}".encode()).digest())[:80]


def joint(left, right):
    from scipy.sparse import csr_matrix
    m = (left + right).tocsr()
    x, y, values = [], [], []
    for i in range(m.shape[0]):
        a, b = m.indptr[i:i + 2]
        ranked = sorted(range(a, b), key=lambda j: (-m.data[j], m.indices[j]))[:LIMIT]
        mass = sum(m.data[j] for j in ranked)
        for j in ranked:
            x.append(i)
            y.append(m.indices[j])
            values.append(m.data[j] / mass)
    return csr_matrix((values, (x, y)), shape=m.shape, dtype=np.float32)


def propagate(score, matrix):
    ranked = np.argsort(-score, axis=1, kind="stable")[:, :50]
    window = np.take_along_axis(score, ranked, axis=1)
    shifted = window - window[:, -1:] + 1e-6
    seed = np.zeros_like(score)
    np.put_along_axis(seed, ranked, shifted, axis=1)
    first = (matrix.T @ seed.T).T
    second = (matrix.T @ first.T).T
    return .60 * score + .30 * first + .10 * second


def assess(scores, panel, name):
    labels = partitions(panel)
    strat = {"all": [(i, row) for i, row in enumerate(labels)
                     if panel["tasks"][i]["id"] not in panel["notes"].get("fit", [])]}
    if name == "icici_rehearsal":
        strat["icici_withdrawal"] = [(i, labels[i]) for i, t in enumerate(panel["tasks"]) if t["id"] in {"23", "24"}]
        strat["icici_latest"] = [(i, labels[i]) for i, t in enumerate(panel["tasks"]) if t["id"] == "26"]
    result = {}
    for arm, s in scores.items():
        order = np.argsort(-s, axis=1, kind="stable")
        inv = np.argsort(order, axis=1)
        ranks = {group: [[int(min(inv[i, g])) + 1 if g else None for g in row[idx]]
                         for i, row in items]
                 for group, items in strat.items() for idx in [0]}
        for group, items in strat.items():
            for idx, suffix in [(1, "_doc"), (2, "_zero")]:
                ranks[group + suffix] = [
                    [int(min(inv[i, g])) + 1 if g else (len(inv[i]) + 1 if idx == 1 else None)
                     for g in row[idx]] for i, row in items]
        def measure(rr):
            return {k: dict(hits=sum(x <= k for row in rr for x in row if x is not None),
                            labels=sum(x is not None for row in rr for x in row),
                            complete=sum(bool([x for x in row if x is not None])
                                         and all(x <= k for x in row if x is not None) for row in rr),
                            complete_all_labels=sum(bool(row) and all(x is not None and x <= k for x in row) for row in rr),
                            tasks=sum(any(x is not None for x in row) for row in rr))
                    for k in (5, 20, 100)}
        result[arm] = {group: measure(rr) for group, rr in ranks.items()}
        if arm == "dense":
            baseline = {"dense": ranks}
        else:
            for base, br in baseline.items():
                for group, rr in ranks.items():
                    for k in (5, 20, 100):
                        transitions = [(x <= k, y <= k) for row, brow in zip(rr, br[group], strict=True)
                                       for x, y in zip(row, brow, strict=True) if x is not None and y is not None]
                        row = result[arm][group][k]
                        row[f"gained_vs_{base}"] = sum(a and not b for a, b in transitions)
                        row[f"lost_vs_{base}"] = sum(b and not a for a, b in transitions)
            if arm == "knn":
                baseline["knn"] = ranks
    result["missing_unit_localizations"] = {group: sum(not g for _, row in items for g in row[0])
                                            for group, items in strat.items()}
    return result


def main_score(args):
    guard_ram(8)
    work = WORK / args.output
    for name in args.corpus or NAMES:
        panel = source(name)
        z, q = dense(name, panel)
        docs = [row["document_id"] for row in panel["units"]]
        s = q @ z.T
        hard_ram()
        t = time.monotonic()
        K, stats, _ = neighbors(z, np.arange(len(z)), docs)
        scores = {"dense": s, "knn": propagate(s, K)}
        graph = {"knn": dict(**stats, fit_s=time.monotonic() - t)}
        costs = {}
        for model_name in ("gliner", "glirel", "relex"):
            p = work / f"p7_{model_name}_{name}"
            if not p.with_suffix(".npz").exists() or not p.with_suffix(".json").exists():
                continue
            data = load(p.with_suffix(".json"))
            costs[model_name] = data["cost"]
            with np.load(p.with_suffix(".npz"), allow_pickle=False) as cache:
                for slot in ("spans", "pairs"):
                    if not len(cache[slot]) and model_name == "gliner" and slot == "pairs":
                        continue
                    if model_name == "glirel" and slot == "spans":
                        continue
                    rows, keys = data_for(data[slot], slot, panel)
                    for lexical in (False, True):
                        t = time.monotonic()
                        matrix, stats, witnesses = neighbors(cache[slot], rows, docs, keys, lexical)
                        tag = f"{model_name}_{slot}_{'exact' if lexical else 'latent'}"
                        graph[tag] = dict(**stats, fit_s=time.monotonic() - t)
                        scores[tag] = propagate(s, matrix)
                        if witnesses and name == "musique_eval80":
                            put(work / f"p7_alias_{tag}.json", witnesses)
                        if slot == "spans":
                            if model_name == "gliner":
                                if not lexical:
                                    gliner = {}
                                gliner[lexical] = matrix
                            else:
                                if not lexical:
                                    relex = {}
                                relex[lexical] = matrix
                        elif model_name == "glirel":
                            scores[f"pipeline_joint_{'exact' if lexical else 'latent'}"] = propagate(s, joint(gliner[lexical], matrix))
                        else:
                            scores[f"relex_joint_{'exact' if lexical else 'latent'}"] = propagate(s, joint(relex[lexical], matrix))
        put(HERE / f"p7_{name}.json", dict(cost=costs, graph=graph, results=assess(scores, panel, name)))
        print(name, list(scores), flush=True)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=[*BATCH, "score"])
    parser.add_argument("freeze")
    parser.add_argument("--output", default="run1")
    parser.add_argument("--corpus", action="append", choices=NAMES)
    args = parser.parse_args()
    args.manifest = verify(args.freeze)
    (main_score if args.arm == "score" else main_extract)(args)

