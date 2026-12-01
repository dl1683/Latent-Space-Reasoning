"""P10 label-blind encoding and D2-v4 paired SMOKE scoring."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
from hashlib import sha256
from importlib import metadata
import os
from pathlib import Path
import re
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[1]
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
sys.path[:0] = [str(ATLAS / "reader"), str(ATLAS / "probes/space"), str(SUTRA)]

import numpy as np
import psutil
import torch

import smoke
import reader
import score_round2 as r2
from encode import BATCHES, MAX_TOKENS, PREFIXES, SPECS, load, local_path, mean_pool, normalize
from schema import KEY_MATERIAL, checked
from astra.tools.thermal_guard import thermal_pace

smoke.np = np
SMOKE_PANELS = (*smoke.PANELS,)
PANELS = (*SMOKE_PANELS, "loong_paper")
ARMS = {"bge": ("cls", 384, 512), "nomic": ("mean", 768, 2048)}
CAPS = ("20", "50", "100", "equal_tokens")
VARIANTS = ("isolated", "envelope", "late", "isolated_span_mean")
FREEZE = HERE / "FREEZE.json"
OUTPUT = smoke.DATA / "probes/envelope"
NOMIC_CODE = "7710840340a098cfb869c4f65e87cf2b1b70caca"
RAM_LIMIT = 57.5e9
DEADLINE_SECONDS = 1500
HEAD = re.compile(r"^(?:#{1,6}\s+\S|(?:chapter|section|part|annex(?:ure)?|appendix)\s+(?:[IVXLC]+|\d+|[A-Z])(?:[ .:—-]|$))", re.I)
DATE_IN_LINE = re.compile(r"^(?:\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4}|\d{4}-\d\d-\d\d)$")
DATE_FIELD = re.compile(r"^(?:(?:document|issue|effective|publication|revision|last updated|release)\s+date|date|effective from)\s*:\s*(.+)$", re.I)
STATUS_FIELD = re.compile(r"^(?:document\s+)?status\s*:\s*(.+)$", re.I)
STATUS_MARKER = re.compile(r"^(withdrawn|rescinded|superseded|repealed)(?:\s+(?:with effect|w\.e\.f\.|as of|by|on)\b|[.:]?$)", re.I)
CIRCULAR = re.compile(r"^(?:(?:(?:Document|Circular|Instrument|Notification)\s+(?:code|id|no\.?|number))\s*:\s*(.+)|((?:RBI|SEBI|IRDAI|NPCI)/[A-Z0-9./-]+))$", re.I)


def cache_paths(name, arm):
    pointer = smoke.D2_V3 / f"pointer-{arm}-{name}.json"
    directory = checked(Path(smoke.read_json(pointer)["path"]), smoke.DATA / "enc" / name / arm)
    pool = ARMS[arm][0]
    return pointer, directory / "meta.json", directory / f"doc-{pool}.npy", directory / f"query-{pool}.npy"


def platform():
    return {"python": sys.version, **{name: metadata.version(name) for name in
            ("numpy", "torch", "transformers", "tokenizers", "psutil", "threadpoolctl")}}


def freeze(path):
    files = [Path(__file__), HERE / "PROTOCOL.md", smoke.SMOKE, smoke.PANEL_FREEZE,
             *r2.LABEL_FILES.values(), smoke.HERE / "smoke.py", smoke.HERE / "score_round2.py",
             smoke.HERE / "r2_contract.py", smoke.HERE / "reader.py",
             smoke.HERE / "s0_round2.py", smoke.SPACE / "build_panels.py",
             smoke.SPACE / "encode.py", smoke.SPACE / "score.py", smoke.BENCH / "schema.py",
             smoke.BENCH / "lexical.py", smoke.BENCH / "loaders.py",
             ATLAS.parents[1] / "experiments/memory/verified_source_tool.py"]
    for name in PANELS:
        files.extend((smoke.D2 / f"{name}.json", smoke.D2_V3 / f"{name}.json"))
        for arm in ARMS:
            files.extend(cache_paths(name, arm))
    for arm in ARMS:
        root = local_path(arm)
        files.extend(root / part for part in ("config.json", "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"))
    nomic_code = local_path("nomic").parents[2] / "models--nomic-ai--nomic-bert-2048/snapshots" / NOMIC_CODE
    module_code = (Path.home() / ".cache/huggingface/modules/transformers_modules/nomic-ai/nomic-bert-2048"
                   / NOMIC_CODE)
    for directory in (nomic_code, module_code):
        files.extend(directory / filename for filename in
                     ("configuration_hf_nomic_bert.py", "modeling_hf_nomic_bert.py"))
    files.extend(reader.LAYA / "tokenizer" / part for part in
                 ("tokenizer.json", "tokenizer_config.json"))
    smoke.write_freeze(path, files, created_utc=datetime.now(timezone.utc).isoformat(),
                       models={arm: SPECS[arm] for arm in ARMS}, caps=CAPS, variants=VARIANTS,
                       panels=PANELS, runtime=platform())


def cache(name, arm, panel, previous):
    _, meta_path, doc_file, query_file = cache_paths(name, arm)
    meta = smoke.read_json(meta_path)
    content = [[row[field] for row in previous[table]]
               for table, field in (("units", "text"), ("tasks", "question"))]
    if meta["input_ids"] != [smoke.identity(values) for values in content]:
        raise ValueError(f"{name}/{arm}: cache input hash mismatch")
    if (meta["model_identity"]["weights"] != list(SPECS[arm])
            or meta["model_identity"]["token_limit"] != MAX_TOKENS):
        raise ValueError("Cache is from a different encoder or token cap")

    def remap(rows, original, field, path):
        smoke.check_hash(path, meta["vector_sha256"][path.name])
        values = np.load(path, allow_pickle=False)
        if values.shape != (len(original), ARMS[arm][1]) or values.dtype != np.float16:
            raise ValueError("Malformed shared encoding")
        old = {u["id"]: (i, u[field]) for i, u in enumerate(original)}
        new = {u["id"]: u[field] for u in rows}
        if len(old) != len(original) or len(new) != len(rows) or new != {k: v[1] for k, v in old.items()}:
            raise ValueError(f"{name}/{arm}: source or query ID/content drift")
        return smoke.normalized(values[[old[row["id"]][0] for row in rows]].astype(np.float32))

    return (remap(panel["units"], previous["units"], "text", doc_file),
            remap(panel["tasks"], previous["tasks"], "question", query_file))


def collapsed(value, cap):
    return " ".join(value.split())[:cap]


def first_field(lines, pattern):
    return next((match[1] for line in lines if (match := pattern.match(line))), "")


def provenance(name, doc_id, source, text, units):
    title = collapsed(source["title"].strip("# "), 180)
    header = [line.strip() for line in text[:4096].splitlines() if line.strip()][:24]
    date = first_field(header, DATE_FIELD) or (
        title[:10] if re.match(r"^\d{4}-\d\d-\d\dT", title) else "")
    if not date and name == "icici_rehearsal":
        date = next((line for line in header[:12] if DATE_IN_LINE.fullmatch(line)), "")
    status = first_field(header, STATUS_FIELD) or first_field(header, STATUS_MARKER).lower()
    explicit_id = next((match[1] or match[2] for line in header
                        if (match := CIRCULAR.fullmatch(line))), "") if name == "icici_rehearsal" else ""
    logical_id = doc_id[:12] if re.fullmatch(r"[0-9a-f]{64}", doc_id) else doc_id
    fields = {"title": title, "doc_id": collapsed(logical_id, 64),
              "date": collapsed(date, 64), "status": collapsed(status, 64)}
    if explicit_id and explicit_id.casefold() != fields["doc_id"].casefold():
        fields["doc_id"] += " / " + collapsed(explicit_id, 72)
    headings, position = [], 0
    for line in text.splitlines(keepends=True):
        heading = line.strip()
        if HEAD.match(heading) and collapsed(heading.strip("# "), 180) != title:
            headings.append((position + len(line) - len(line.lstrip()),
                             collapsed(heading.strip("# "), 100)))
        position += len(line)
    starts = [position for position, _ in headings]
    for index, row in units:
        preceding = bisect_right(starts, row["start"]) - 1
        yield index, dict(fields, section=headings[preceding][1] if preceding >= 0 else "")


def verified_documents(name, panel):
    units = defaultdict(list)
    root = smoke.D2 / "sources/leaves"
    for i, row in enumerate(panel["units"]):
        units[row["document_id"]].append((i, row))
    for doc_id, members in units.items():
        source = panel["sources"][doc_id]
        version = source["version"]
        if not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError("Invalid source version")
        path = checked(root / f"{version}.txt", root)
        data = path.read_bytes()
        if sha256(data).hexdigest() != version or len(data) != source["bytes"]:
            raise ValueError("Pinned document hash or size drift")
        text = data.decode("utf-8")
        if KEY_MATERIAL.search(text):
            raise ValueError("Source matched the private-material filter")
        for _, row in members:
            raw = data[row["start_byte"]:row["end_byte"]]
            if (text[row["start"]:row["end"]] != row["text"] or raw != row["text"].encode()
                    or sha256(raw).hexdigest() != row["span_sha256"]):
                raise ValueError(f"{name}: invalid pinned unit span")
        yield doc_id, source, text, members


def passage(tok, arm, texts, model, state, *, span_mean=False):
    ordered = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
    prefix = PREFIXES[arm][0]
    prefix_tokens = len(tok(prefix, add_special_tokens=False)["input_ids"])
    output = np.empty((len(texts), ARMS[arm][1]), dtype=np.float16)
    stats = Counter()
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for left in range(0, len(ordered), BATCHES[arm]):
        safe_batch(state)
        rows = ordered[left:left + BATCHES[arm]]
        batch = tok([prefix + texts[i] for i in rows], padding=False, truncation=False, verbose=False)
        stats["truncated_units"] += sum(len(seq) > MAX_TOKENS for seq in batch["input_ids"])
        features = tok([prefix + texts[i] for i in rows], padding=True, truncation=True,
                       max_length=MAX_TOKENS, return_tensors="pt").to("cuda")
        stats["attended_tokens"] += int(features["attention_mask"].sum())
        mask = features["attention_mask"]
        hidden = model(**features).last_hidden_state
        if span_mean:
            pos = torch.arange(mask.shape[1], device=mask.device)[None, :]
            own = (pos > prefix_tokens) & (pos < mask.sum(dim=1, keepdim=True) - 1)
            if not bool(own.any(dim=1).all()):
                raise ValueError("Empty passage after isolating own tokens")
            values = mean_pool(hidden, own)
        else:
            values = hidden[:, 0] if arm == "bge" else mean_pool(hidden, mask)
        output[rows] = normalize(values).to(torch.float16).cpu().numpy()
        thermal_pace(target_c=82, sync_cuda=False)
    return output, dict(stats, seconds=time.monotonic() - start,
                        peak_reserved=torch.cuda.max_memory_reserved())


def span_windows(tok, arm, document_rows, count):
    prefix = tok(PREFIXES[arm][0], add_special_tokens=False)["input_ids"]
    if tok.num_special_tokens_to_add() != 2 or tok.cls_token_id is None or tok.sep_token_id is None:
        raise ValueError("Unexpected special token layout")
    usable = ARMS[arm][2] - len(prefix) - 2
    halo = usable // 8
    core = usable - 2 * halo
    scheduled, coverage = [], np.zeros(count, dtype=np.int32)
    stats = Counter()
    for _, _, text, members in document_rows:
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        tokens, offsets = encoded["input_ids"], encoded["offset_mapping"]
        starts, ends = list(zip(*offsets, strict=True))
        if list(starts) != sorted(starts) or list(ends) != sorted(ends):
            raise ValueError("Nonmonotonic tokenizer offsets")
        core_size = len(tokens) if len(tokens) <= usable else core
        stats["documents"] += 1
        stats["windowed_documents"] += len(tokens) > usable
        stats["source_tokens"] += len(tokens)
        pieces = defaultdict(list)
        for i, row in members:
            a = bisect_right(ends, row["start"])
            b = bisect_left(starts, row["end"])
            if a >= b or starts[a] < row["start"] or ends[b-1] > row["end"]:
                raise ValueError(f"Unit {i}: empty or crossed tokenizer boundary")
            coverage[i] = b - a
            stats["units_over_isolated_cap"] += b - a + len(prefix) + 2 > MAX_TOKENS
            for start in range(a // core_size * core_size, b, core_size):
                pieces[start].append((i, max(a, start), min(b, start + core_size)))
        for start, spans in pieces.items():
            lo = max(start - halo, 0)
            hi = min(len(tokens), start + core_size + halo)
            ids = [tok.cls_token_id, *prefix, *tokens[lo:hi], tok.sep_token_id]
            if len(ids) > ARMS[arm][2]:
                raise ValueError("Window exceeds encoder position allowance")
            shift = len(prefix) + 1 - lo
            scheduled.append((ids, [(i, a + shift, b + shift) for i, a, b in spans]))
            stats["attended_tokens"] += len(ids)
    if not (coverage > 0).all():
        raise ValueError("Missing units in scheduled token states")
    stats["windows"] = len(scheduled)
    stats["max_positions"] = max(len(ids) for ids, _ in scheduled)
    return sorted(scheduled, key=lambda job: len(job[0])), coverage, stats


def late(tok, arm, model, state, windows, coverage, stats):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    width = ARMS[arm][1]
    totals = np.zeros((len(coverage), width), dtype=np.float32)
    seen = np.zeros_like(coverage)
    offset = 0
    while offset < len(windows):
        safe_batch(state)
        # Bound padded tokens and the quadratic attention workspace.
        length = len(windows[offset][0])
        count = min(32, max(1, (16_384 if arm == "bge" else 8_192) // length))
        # Recheck the padded length at the actual batch right edge.
        count = min(count, len(windows) - offset)
        while count * len(windows[offset + count - 1][0]) > (16_384 if arm == "bge" else 8_192):
            count -= 1
        batch = windows[offset:offset + count]
        features = tok.pad({"input_ids": [ids for ids, _ in batch]}, padding=True,
                           return_tensors="pt").to("cuda")
        hidden = model(**features).last_hidden_state
        if hidden.shape != (*features["input_ids"].shape, width):
            raise ValueError("Encoder failed to emit one hidden state per token")
        scan = torch.nn.functional.pad(hidden.float().cumsum(1), (0, 0, 1, 0))
        batch_row, unit_ids, left, right = zip(*(
            (row, i, a, b) for row, (_, spans) in enumerate(batch) for i, a, b in spans), strict=True)
        ix, a, b = torch.tensor((batch_row, left, right), device="cuda").unbind(0)
        np.add.at(totals, list(unit_ids), (scan[ix, b] - scan[ix, a]).cpu().numpy())
        np.add.at(seen, list(unit_ids), np.subtract(right, left))
        thermal_pace(target_c=82, sync_cuda=False)
        offset += count
    if not np.array_equal(seen, coverage):
        raise ValueError("Missing or duplicate contextual tokens at pooling")
    output = smoke.normalized(totals / seen[:, None].astype(np.float32)).astype(np.float16)
    return output, dict(stats, seconds=time.monotonic() - started,
                        peak_reserved=torch.cuda.max_memory_reserved())


def safe_batch(state):
    if psutil.virtual_memory().used >= RAM_LIMIT:
        raise MemoryError("Host RAM self-guard reached 57.5 GB")
    if time.monotonic() > state:
        raise TimeoutError("Frozen encode ceiling reached")


def save_bank(directory, name, arm, variant, vectors):
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors.astype(np.float32), axis=1) < .99):
        raise ValueError("Invalid output embeddings")
    path = directory / f"{name}-{arm}-{variant}.npy"
    with path.open("xb") as stream:
        np.save(stream, vectors, allow_pickle=False)
    return smoke.digest(path)


@torch.inference_mode()
def encode_all(directory, expected):
    reader.claim_ok()
    started = time.monotonic()
    state = started + DEADLINE_SECONDS
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(5.5e9 / torch.cuda.get_device_properties(0).total_memory)
    directory.mkdir(parents=True, exist_ok=False)
    built, model_loads = {}, {}
    for name in PANELS:
        panel = smoke.read_json(smoke.D2 / f"{name}.json")
        previous = smoke.read_json(smoke.D2_V3 / f"{name}.json")
        for arm in ARMS:
            cache(name, arm, panel, previous)
    for arm in ARMS:
        safe_batch(state)
        before = time.monotonic()
        tok, model = load(arm)
        if not tok.is_fast or model.config.max_position_embeddings < ARMS[arm][2]:
            raise ValueError("Offset mapping or position budget unavailable")
        model_loads[arm] = time.monotonic() - before
        # The real checkpoint must emit native-size rows, including a full-width late window.
        for length in (32, ARMS[arm][2]):
            seed = tok("test", add_special_tokens=False)["input_ids"][0]
            sample = torch.tensor([[tok.cls_token_id] + [seed] * (length - 2) + [tok.sep_token_id]],
                                  device="cuda")
            hidden = model(input_ids=sample, attention_mask=torch.ones_like(sample)).last_hidden_state
            if hidden.shape != (1, length, ARMS[arm][1]) or not bool(torch.isfinite(hidden).all()):
                raise ValueError("Checkpoint failed contextual token-state canary")
            thermal_pace(target_c=82)
            del hidden
        for name in PANELS:
            safe_batch(state)
            before = time.monotonic()
            # The encoding path reads only the source roster and unit text/locators.
            source_panel = smoke.read_json(smoke.D2 / f"{name}.json")
            units = source_panel["units"]
            documents = list(verified_documents(name, source_panel))
            del source_panel
            texts = [unit["text"] for unit in units]
            metadata_counts, document_counts = Counter(), Counter()
            enveloped = [""] * len(units)
            for doc_id, source, text, members in documents:
                seen = set()
                for i, fields in provenance(name, doc_id, source, text, members):
                    available = {key: value for key, value in fields.items() if value}
                    seen.update(available)
                    metadata_counts.update(available.keys())
                    enveloped[i] = " | ".join(f"{key}: {value}" for key, value in available.items()) + "\n" + texts[i]
                document_counts.update(seen)
            if not all(enveloped):
                raise ValueError("Missing envelope rows")
            windows, coverage, stats = span_windows(tok, arm, documents, len(units))
            setup_seconds = time.monotonic() - before
            result = {}
            for variant in ("envelope", "isolated_span_mean", "late"):
                if variant == "late":
                    values, cost = late(tok, arm, model, state, windows, coverage, stats)
                else:
                    values, cost = passage(tok, arm, enveloped if variant == "envelope" else texts,
                                           model, state, span_mean=variant == "isolated_span_mean")
                if variant == "isolated_span_mean":
                    baseline = smoke.read_json(cache_paths(name, arm)[1])
                    if cost["attended_tokens"] != baseline["doc"]["tokens"]:
                        raise ValueError(f"{name}/{arm}: isolated input token count differs from P1")
                result[variant] = dict(cost, sha256=save_bank(directory, name, arm, variant, values))
                print(arm, name, variant, cost, flush=True)
            built.setdefault(name, {})[arm] = dict(variants=result, metadata_units=dict(metadata_counts),
                metadata_documents=dict(document_counts), setup_seconds=setup_seconds, documents=len(documents))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    smoke.write_json(directory / "ENCODING.json", dict(freeze_sha256=expected, by_panel=built,
                     wall_s=time.monotonic() - started, model_load_s=model_loads, training_tokens=0))
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(
        f"ran {directory / 'ENCODING.json'}\n", encoding="utf-8")


def loong_entries(panel):
    ids = {row["id"]: i for i, row in enumerate(panel["units"])}
    bags = [smoke.words(row["text"]) for row in panel["units"]]
    for task in panel["tasks"]:
        question = smoke.words(task["question"])
        needs = []
        for i, group in enumerate(task["groups"]):
            indices = [ids[uid] for uid in group["units"]]
            needs.append(dict(label=f"{i + 1}. {group['label']}", alternatives=[[k] for k in indices],
                              authority=False, zero_overlap=bool(indices) and
                              all(not (question & bags[k]) for k in indices)))
        yield dict(id=task["id"], needs=needs)


def score_all(directory, expected):
    began = time.monotonic()
    encoding = smoke.read_json(directory / "ENCODING.json")
    if encoding["freeze_sha256"] != expected:
        raise ValueError("Encoding belongs to another freeze")
    tokenizer = reader.load_tokenizer()
    manifest = smoke.read_json(smoke.SMOKE)
    results = {}
    for name in PANELS:
        panel = smoke.read_json(smoke.D2 / f"{name}.json")
        previous = smoke.read_json(smoke.D2_V3 / f"{name}.json")
        if name in SMOKE_PANELS:
            roster = manifest[name]["tasks"]
            entries = list(r2.sufficient_needs(name, roster, panel))
        else:
            roster = [dict(index=i) for i in range(len(panel["tasks"]))]
            entries = list(loong_entries(panel))
        lexical = smoke.lexical_scores(panel, roster)
        keys = r2.unit_keys(panel)
        evaluator = r2.EvidenceEvaluator(panel, tokenizer)
        arms = {}
        for arm in ARMS:
            isolated, queries = cache(name, arm, panel, previous)
            banks = {"isolated": isolated}
            for variant in VARIANTS[1:]:
                path = directory / f"{name}-{arm}-{variant}.npy"
                smoke.check_hash(path, encoding["by_panel"][name][arm]["variants"][variant]["sha256"])
                values = np.load(path, allow_pickle=False)
                if values.shape != isolated.shape or values.dtype != np.float16:
                    raise ValueError("New bank does not match frozen unit dimensions")
                banks[variant] = smoke.normalized(values.astype(np.float32))
            orderings = defaultdict(list)
            for entry, item, bm25 in zip(entries, roster, lexical, strict=True):
                query = queries[item["index"]]
                scores = {variant: values @ query for variant, values in banks.items()}
                native = r2.flat_orders(scores["isolated"], bm25, keys)
                for variant, score in scores.items():
                    orderings[variant].append(evaluator.rank_cases(r2.stable_rank(score, keys), entry))
                for variant, order in native.items():
                    if variant != "flat_dense":
                        orderings[variant].append(evaluator.rank_cases(order, entry))
            arms[arm] = summarize(orderings)
            print("scored", name, arm, {k: v["summary"]["100"]["complete"] for k, v in arms[arm].items()},
                  flush=True)
        results[name] = arms
    gates = {}
    for arm in ARMS:
        def metric(key, field, panels=SMOKE_PANELS):
            return sum(results[panel][arm][key]["summary"]["100"][field] for panel in panels)
        for variant in ("envelope", "late"):
            criteria = dict(authority_up=metric(variant, "authority") > metric("isolated", "authority"),
                            icici_complete_preserved=metric(variant, "complete", ("icici_rehearsal",)) >=
                            metric("isolated", "complete", ("icici_rehearsal",)),
                            pooled_complete_preserved=metric(variant, "complete") >= metric("isolated", "complete"),
                            pooled_zero_preserved=metric(variant, "zero_overlap") >= metric("isolated", "zero_overlap"))
            if variant == "late":
                criteria["authority_above_mean"] = metric(variant, "authority") > metric("isolated_span_mean", "authority")
            gates[f"{arm}/{variant}"] = dict(criteria, passed=all(criteria.values()))
    smoke.write_json(directory / "SCORES.json", dict(freeze_sha256=expected, encoding_sha256=smoke.digest(
                     directory / "ENCODING.json"), by_panel=results, gate=gates,
                     cpu_wall_s=time.monotonic() - began, training_tokens=0))


def summarize(orderings):
    summary = {}
    comparisons = {"envelope": ("isolated",), "late": ("isolated", "isolated_span_mean"),
                   "isolated_span_mean": ("isolated",)}
    for variant, rows in orderings.items():
        metrics = r2.summarize(rows)
        for cap in CAPS:
            totals = metrics[cap]
            totals["total_needs"] = sum(len(row["needs"]) for row in rows)
            totals["localized_total"] = totals["total_needs"] - totals["unresolved"]
            for field in ("zero_overlap", "authority"):
                totals[f"{field}_total"] = sum(n[field] for row in rows for n in row["needs"])
            totals["complete_localized"] = sum(bool(ranks) and max(ranks) <= row["budgets"][cap]["opened_units"]
                for row in rows if (ranks := [n["rank"] for n in row["needs"] if n["rank"] is not None]))
        paired = {}
        for control in comparisons.get(variant, ()):
            by_cap = {}
            for cap in CAPS:
                pair = r2.paired(rows, orderings[control], cap)
                strata = {field: Counter() for field in ("zero_overlap", "authority", "all")}
                for row, changes in zip(rows, pair["tasks"], strict=True):
                    labels = {need["label"]: need for need in row["needs"]}
                    for outcome in ("gained", "lost"):
                        for label in changes[outcome]:
                            strata["all"][outcome] += 1
                            for field in ("zero_overlap", "authority"):
                                if labels[label][field]:
                                    strata[field][outcome] += 1
                pair["need_deltas"] = {field: {k: count[k] for k in ("gained", "lost")}
                                       for field, count in strata.items()}
                by_cap[cap] = pair
            paired[control] = by_cap
        summary[variant] = dict(summary={cap: metrics[cap] for cap in CAPS}, paired=paired,
            per_task=[dict(row, budgets={cap: row["budgets"][cap] for cap in CAPS}) for row in rows])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "encode", "score"))
    parser.add_argument("--freeze-sha")
    parser.add_argument("--manifest", type=Path, default=FREEZE)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.manifest)
        return
    frozen = smoke.verify_freeze(args.manifest, args.freeze_sha)
    if frozen["runtime"] != platform():
        raise ValueError("Runtime differs from frozen environment")
    directory = OUTPUT / args.freeze_sha
    if args.stage == "encode":
        encode_all(directory, args.freeze_sha)
    else:
        smoke.cpu_guard(lambda: score_all(directory, args.freeze_sha))


if __name__ == "__main__":
    main()
